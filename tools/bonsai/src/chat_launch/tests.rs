use super::*;

#[test]
fn model_preparation_overlaps_independent_work_and_joins_before_handoff() -> crate::Result<()> {
    let (started, awaiting_start) = std::sync::mpsc::sync_channel(1);
    let (release, awaiting_release) = std::sync::mpsc::sync_channel(1);
    let verified = AtomicBool::new(false);
    let runtime_verified = &verified;
    let built = parallel_model_preparation(
        move || {
            started.send(()).map_err(|error| error.to_string())?;
            awaiting_release
                .recv_timeout(Duration::from_secs(2))
                .map_err(|error| error.to_string())?;
            runtime_verified.store(true, Ordering::Release);
            Ok(())
        },
        || {
            awaiting_start
                .recv_timeout(Duration::from_secs(2))
                .map_err(|error| error.to_string())?;
            release.send(()).map_err(|error| error.to_string())?;
            Ok(json!({"BrokerPath": "built.exe"}))
        },
    )?;
    assert!(verified.load(Ordering::Acquire));
    assert_eq!(built, json!({"BrokerPath": "built.exe"}));
    Ok(())
}

fn wait_for_preparation_peer_failure(stopped: &AtomicBool) -> crate::Result<()> {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    loop {
        if let Err(error) = crate::startup_cancel::checkpoint() {
            stopped.store(true, Ordering::Release);
            return Err(error);
        }
        if std::time::Instant::now() >= deadline {
            return Err("Preparation peer did not cancel.".into());
        }
        std::thread::yield_now();
    }
}

#[test]
fn model_preparation_failure_cancels_joins_peer_and_keeps_original_error() -> crate::Result<()> {
    for runtime_fails in [true, false] {
        let (started, awaiting_start) = std::sync::mpsc::sync_channel(1);
        let (ready, awaiting_ready) = std::sync::mpsc::sync_channel(1);
        let stopped = AtomicBool::new(false);
        let runtime_stopped = &stopped;
        let result = parallel_model_preparation(
            move || {
                started.send(()).map_err(|error| error.to_string())?;
                awaiting_ready
                    .recv_timeout(Duration::from_secs(2))
                    .map_err(|error| error.to_string())?;
                if runtime_fails {
                    Err("Invalid runtime checksum.".into())
                } else {
                    wait_for_preparation_peer_failure(runtime_stopped)
                }
            },
            || {
                awaiting_start
                    .recv_timeout(Duration::from_secs(2))
                    .map_err(|error| error.to_string())?;
                ready.send(()).map_err(|error| error.to_string())?;
                if runtime_fails {
                    wait_for_preparation_peer_failure(&stopped).map(|()| Value::Null)
                } else {
                    Err("Broker build failed.".into())
                }
            },
        );
        assert_eq!(
            result,
            Err(if runtime_fails {
                "Invalid runtime checksum.".into()
            } else {
                "Broker build failed.".into()
            })
        );
        assert!(stopped.load(Ordering::Acquire));
        crate::startup_cancel::checkpoint()?;
    }
    Ok(())
}

#[test]
fn model_preparation_unwind_cancels_and_joins_the_other_arm() {
    let (started, awaiting_start) = std::sync::mpsc::sync_channel(1);
    let stopped = AtomicBool::new(false);
    let result = parallel_model_preparation(
        move || {
            awaiting_start
                .recv_timeout(Duration::from_secs(2))
                .map_err(|error| error.to_string())?;
            std::panic::resume_unwind(Box::new("Synthetic runtime preparation unwind."));
        },
        || {
            started.send(()).map_err(|error| error.to_string())?;
            wait_for_preparation_peer_failure(&stopped).map(|()| Value::Null)
        },
    );
    assert_eq!(result, Err("Model preparation worker panicked.".into()));
    assert!(stopped.load(Ordering::Acquire));
}

// Exercise backend selection/argument policy independently of the early window
// handoff. This records the fully prepared launch without a real UI or model.
fn execute(
    plan: Plan,
    operations: &mut (impl LaunchOperations + ?Sized),
    working: &Path,
) -> crate::Result<Value> {
    let chat = plan.request.chat_path.clone();
    let models_only = plan.request.speech_models_only;
    let environment = graphics_environment(plan.request.graphics_backend);
    let prepared = prepare_backend(plan, operations, working)?;
    if models_only {
        return Ok(prepared);
    }
    let arguments = prepared["Arguments"]
        .as_array()
        .ok_or("Missing prepared arguments.")?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(OsString::from)
                .ok_or_else(|| "Invalid argument.".to_owned())
        })
        .collect::<crate::Result<Vec<_>>>()?;
    let chat = chat.unwrap_or_else(|| working.parent().unwrap_or(working).join("built-chat.exe"));
    let code = operations.launch(&chat, &arguments, working, &environment)?;
    if code != 0 {
        return Err(format!("Chat stopped with exit code {code}."));
    }
    Ok(prepared)
}

#[derive(Debug, Eq, PartialEq)]
enum Event {
    Inference(Value),
    Models(String, bool),
    Apps(Vec<String>, bool),
    Native(String, bool),
    Keys(PathBuf),
    Launch(PathBuf, Vec<OsString>, PathBuf, BTreeMap<String, String>),
}

struct Recorder {
    root: PathBuf,
    events: Vec<Event>,
    artifact_requests: Vec<Value>,
    artifact_error: Option<&'static str>,
    exit_code: u32,
    fail_native: bool,
    fail_inference: bool,
    queue_update: bool,
}

impl Recorder {
    const fn new(root: PathBuf) -> Self {
        Self {
            root,
            events: Vec::new(),
            artifact_requests: Vec::new(),
            artifact_error: None,
            exit_code: 0,
            fail_native: false,
            fail_inference: false,
            queue_update: false,
        }
    }

    fn launch(&self) -> crate::Result<(&Path, &[OsString], &Path)> {
        self.events
            .iter()
            .find_map(|event| match event {
                Event::Launch(path, arguments, working, _) => {
                    Some((path.as_path(), arguments.as_slice(), working.as_path()))
                }
                _ => None,
            })
            .ok_or_else(|| "No recorded launch.".into())
    }
}

impl LaunchOperations for Recorder {
    fn prepare_model_artifacts(&mut self, request: &Request, _working: &Path) -> crate::Result<()> {
        // Deferred setup starts after the early UI opens, before the prepared
        // broker handoff. A startup-request launch is that early window only.
        assert!(
            self.events.iter().all(|event| {
                !matches!(event, Event::Launch(_, arguments, ..)
                    if !arguments.iter().any(|argument| argument == "--startup-request"))
            }),
            "Artifacts must be ready before broker handoff."
        );
        self.artifact_requests
            .push(serde_json::to_value(request).map_err(|error| error.to_string())?);
        if let Some(error) = self.artifact_error {
            return Err(error.into());
        }
        Ok(())
    }

    fn prepare_inference_runtime(
        &mut self,
        request: &Request,
        working: &Path,
    ) -> crate::Result<()> {
        self.events.push(Event::Inference(runtime_provision_request(
            request, working,
        )));
        if self.fail_inference {
            return Err("Deliberate inference preparation failure.".into());
        }
        Ok(())
    }

    fn prepare_speech_models(
        &mut self,
        request: &Request,
        model: &str,
        _working: &Path,
    ) -> crate::Result<Value> {
        self.events
            .push(Event::Models(model.into(), request.speech_models_only));
        Ok(json!({
            "CanaryModelPath": self.root.join(if request.use_asr_weight_edit() {
                "asr-decoder-mixed-q0-r1.gguf"
            } else {
                "Qwen3-ASR-1.7B-Q8_0.gguf"
            }),
            "TtsModelPath": self.root.join("talker.gguf"),
            "TtsCodecPath": self.root.join("codec.gguf"),
            "TtsVoiceModelPath": self.root.join("voice.gguf"),
            "TotalBytes": 1,
        }))
    }

    fn build_chat_apps(
        &mut self,
        request: &Request,
        packages: &[&str],
        _working: &Path,
    ) -> crate::Result<Value> {
        self.events.push(Event::Apps(
            packages.iter().map(ToString::to_string).collect(),
            request.force_build,
        ));
        Ok(json!({
            "ChatPath": self.root.join("built-chat.exe"),
            "BrokerPath": self.root.join("built-broker.exe"),
        }))
    }

    fn build_speech_services(
        &mut self,
        request: &Request,
        model: &str,
        _working: &Path,
    ) -> crate::Result<Value> {
        self.events
            .push(Event::Native(model.into(), request.force_build));
        if self.fail_native {
            return Err("Deliberate native build failure.".into());
        }
        Ok(json!({
            "AsrPath": self.root.join("built-asr.exe"),
            "TtsPath": self.root.join("built-tts.exe"),
        }))
    }

    fn create_frontend_key(&mut self, parent: &Path) -> crate::Result<PathBuf> {
        self.events.push(Event::Keys(parent.into()));
        Ok(parent.join("frontend.key"))
    }

    fn launch(
        &mut self,
        executable: &Path,
        arguments: &[OsString],
        working: &Path,
        environment: &BTreeMap<String, String>,
    ) -> crate::Result<u32> {
        if self.queue_update {
            let startup = PathBuf::from(value_after(arguments, "--startup-request")?);
            fs::write(startup.with_extension("update.json"), b"{}")
                .map_err(|error| error.to_string())?;
        }
        self.events.push(Event::Launch(
            executable.into(),
            arguments.to_vec(),
            working.into(),
            environment.clone(),
        ));
        Ok(self.exit_code)
    }
}

#[test]
fn installer_handoff_requires_acknowledged_update_exit_and_ignores_ordinary_close()
-> crate::Result<()> {
    for (code, queue, accepted, handed_off) in [
        (0, true, true, false),
        (42, false, false, false),
        (42, true, true, true),
        (7, true, false, false),
    ] {
        let fixture = fixture("update-exit-handshake")?;
        let mut recorder = Recorder::new(fixture.root.clone());
        recorder.exit_code = code;
        recorder.queue_update = queue;
        let result = launch_pending(
            plan(fixture.request)?.request,
            &mut recorder,
            &fixture.working,
            &fixture.root.join("tools.exe"),
        );
        assert_eq!(result.is_ok(), accepted);
        if let Ok(result) = result {
            assert_eq!(result.get("UpdateHandoff").is_some(), handed_off);
        }
    }
    Ok(())
}

struct Fixture {
    root: PathBuf,
    working: PathBuf,
    request: Value,
}

fn fixture(name: &str) -> crate::Result<Fixture> {
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "Bonsai-ChatLaunchTests-{}-{time}-{name}",
        std::process::id()
    ));
    let working = root.join("session");
    for directory in [
        &root,
        &root.join("data"),
        &root.join("repository"),
        &working,
    ] {
        fs::create_dir_all(directory).map_err(|error| error.to_string())?;
    }
    for name in [
        "chat.exe",
        "built-chat.exe",
        "broker.exe",
        "built-broker.exe",
        "asr.exe",
        "tts.exe",
        "external.key",
    ] {
        fs::write(root.join(name), b"fixture").map_err(|error| error.to_string())?;
    }
    let request = json!({
        "DataDirectory": root.join("data"), "RepositoryRoot": root.join("repository"),
        "WorkingDirectory": working, "ChatPath": root.join("chat.exe"),
        "BrokerPath": root.join("broker.exe"),
    });
    Ok(Fixture {
        root,
        working,
        request,
    })
}

fn plan(value: Value) -> crate::Result<Plan> {
    prepare(
        serde_json::from_value(value).map_err(|error| error.to_string())?,
        true,
    )
}

#[test]
fn placement_survives_deferred_preparation_and_rejects_publisher_selection() -> crate::Result<()> {
    let mut fixture = fixture("placement")?;
    fixture.request["NativeEngine"] = json!(true);
    let default = plan(fixture.request.clone())?;
    let omitted = serde_json::to_value(&default.request).map_err(|error| error.to_string())?;
    assert!(omitted.get("Placement").is_none());
    for value in ["auto", "cpu", "vulkan", "composite"] {
        fixture.request["Placement"] = json!(value);
        let mut recorder = Recorder::new(fixture.root.clone());
        launch_pending(
            plan(fixture.request.clone())?.request,
            &mut recorder,
            &fixture.working,
            &fixture.root.join("maintenance.exe"),
        )?;
        let (_, arguments, _) = recorder.launch()?;
        let request_path = PathBuf::from(value_after(arguments, "--startup-request")?);
        let serialized = fs::read(&request_path).map_err(|error| error.to_string())?;
        let restored: Request =
            serde_json::from_slice(&serialized).map_err(|error| error.to_string())?;
        assert_eq!(restored.placement.map(Placement::as_str), Some(value));
        let result = prepare_backend(prepare(restored, true)?, &mut recorder, &fixture.working)?;
        let arguments = result["Arguments"].as_array().ok_or("Missing arguments.")?;
        assert_eq!(
            arguments
                .array_windows::<2>()
                .filter(|args| args[0] == "--placement" && args[1] == value)
                .count(),
            1
        );
        if value == "vulkan" {
            assert!(arguments.contains(&json!("--no-mmproj")));
            assert!(
                arguments
                    .array_windows::<2>()
                    .any(|[flag, value]| flag == "--kv-cache" && value == "f16")
            );
            assert!(!arguments.contains(&json!("--cpu-prefill-tokens")));
            assert!(!arguments.contains(&json!("--cpu-prefill-gdn")));
        }
        fs::remove_file(request_path).map_err(|error| error.to_string())?;
        fixture.request["NativeEngine"] = json!(false);
        assert!(plan(fixture.request.clone()).is_err());
        fixture.request["NativeEngine"] = json!(true);
    }
    fixture.request["Placement"] = json!("vulkan");
    for (field, value) in [
        ("KvCache", json!("rsq4")),
        ("CpuPrefillTokens", json!(16)),
        ("SpecType", json!("suffix")),
    ] {
        let mut incompatible = fixture.request.clone();
        incompatible[field] = value;
        assert!(plan(incompatible).is_err());
    }
    for invalid in [
        json!("CPU"),
        json!("npu"),
        json!(null),
        json!(true),
        json!(0),
    ] {
        fixture.request["Placement"] = invalid;
        assert!(plan(fixture.request.clone()).is_err());
    }
    fs::remove_dir_all(&fixture.root).map_err(|error| error.to_string())?;
    Ok(())
}

#[test]
fn kv_cache_survives_deferred_preparation_and_rejects_unsupported_selection() -> crate::Result<()> {
    let mut fixture = fixture("kv-cache")?;
    fixture.request["NativeEngine"] = json!(true);
    let default = plan(fixture.request.clone())?;
    let serialized = serde_json::to_vec(&default.request).map_err(|error| error.to_string())?;
    let restored: Request =
        serde_json::from_slice(&serialized).map_err(|error| error.to_string())?;
    assert_eq!(restored.kv_cache, Some(KvCache::Rsq4Kvf));
    for value in ["f16", "rsq4", "rsq4kvf", "rsq4k3v"] {
        fixture.request["KvCache"] = json!(value);
        let prepared = plan(fixture.request.clone())?;
        let serialized =
            serde_json::to_vec(&prepared.request).map_err(|error| error.to_string())?;
        let restored: Request =
            serde_json::from_slice(&serialized).map_err(|error| error.to_string())?;
        let mut recorder = Recorder::new(fixture.root.clone());
        let result = prepare_backend(prepare(restored, true)?, &mut recorder, &fixture.working)?;
        let arguments = result["Arguments"].as_array().ok_or("Missing arguments.")?;
        assert_eq!(
            arguments
                .array_windows::<2>()
                .filter(|args| args[0] == "--kv-cache" && args[1] == value)
                .count(),
            1
        );
    }
    for invalid in [
        json!("F16"),
        json!("rsq3"),
        json!(null),
        json!(true),
        json!(0),
    ] {
        fixture.request["KvCache"] = invalid;
        assert!(plan(fixture.request.clone()).is_err());
    }
    fixture.request["KvCache"] = json!("f16");
    fixture.request["NativeEngine"] = json!(false);
    assert!(plan(fixture.request.clone()).is_err());
    Ok(())
}

#[test]
fn prompt_reuse_survives_deferred_preparation_and_rejects_unsupported_selection()
-> crate::Result<()> {
    let mut fixture = fixture("prompt-reuse")?;
    fixture.request["NativeEngine"] = json!(true);
    for (value, wire) in [
        ("disabled", None),
        ("latest", Some("latest")),
        ("prompt-end-and-latest", Some("prompt-end-and-latest")),
    ] {
        fixture.request["PromptReuse"] = json!(value);
        let prepared = plan(fixture.request.clone())?;
        let serialized =
            serde_json::to_vec(&prepared.request).map_err(|error| error.to_string())?;
        let restored: Request =
            serde_json::from_slice(&serialized).map_err(|error| error.to_string())?;
        let mut recorder = Recorder::new(fixture.root.clone());
        let result = prepare_backend(prepare(restored, true)?, &mut recorder, &fixture.working)?;
        let arguments = result["Arguments"].as_array().ok_or("Missing arguments.")?;
        assert_eq!(
            arguments
                .array_windows::<2>()
                .filter(|args| args[0] == "--prompt-reuse" && args[1] == wire.unwrap_or(""))
                .count(),
            usize::from(wire.is_some())
        );
    }
    for invalid in [
        json!("Latest"),
        json!("approximate"),
        json!(null),
        json!(true),
        json!(0),
    ] {
        fixture.request["PromptReuse"] = invalid;
        assert!(plan(fixture.request.clone()).is_err());
    }
    fixture.request["PromptReuse"] = json!("latest");
    fixture.request["NativeEngine"] = json!(false);
    assert!(plan(fixture.request.clone()).is_err());
    Ok(())
}

fn value_after(arguments: &[OsString], option: &str) -> crate::Result<OsString> {
    arguments
        .array_windows::<2>()
        .find(|pair| pair[0] == option)
        .map(|pair| pair[1].clone())
        .ok_or_else(|| format!("Missing launch option {option}."))
}

#[test]
fn native_defaults_survive_deferred_preparation_and_retired_options_reject() -> crate::Result<()> {
    for native in [None, Some(true)] {
        for workers in [None, Some(1)] {
            let mut fixture = fixture("development-default")?;
            let object = fixture.request.as_object_mut().ok_or("Expected request.")?;
            object.remove("NativeEngine");
            if let Some(native) = native {
                object.insert("NativeEngine".into(), json!(native));
            }
            if let Some(workers) = workers {
                object.insert("NativeRowWorkers".into(), json!(workers));
            }
            object.insert("NoSpeechModels".into(), json!(true));
            let selected_workers = workers.unwrap_or(4);
            let worker_argument = selected_workers.to_string();
            let mut recorder = Recorder::new(fixture.root.clone());
            launch_pending(
                plan(fixture.request)?.request,
                &mut recorder,
                &fixture.working,
                &fixture.root.join("maintenance.exe"),
            )?;
            let (_, arguments, _) = recorder.launch()?;
            let request_path = PathBuf::from(value_after(arguments, "--startup-request")?);
            let serialized: Value =
                serde_json::from_slice(&fs::read(request_path).map_err(|error| error.to_string())?)
                    .map_err(|error| error.to_string())?;
            assert_eq!(serialized["NativeEngine"], true);
            assert_eq!(serialized["NativeRowWorkers"], selected_workers);
            assert!(serialized.get("UseRepackedPtq1").is_none());
            assert!(serialized.get("UseAbliterateLora").is_none());
            assert!(serialized.get("NoAbliterateLora").is_none());
            let prepared = prepare_backend(plan(serialized)?, &mut recorder, &fixture.working)?;
            let arguments = prepared["Arguments"]
                .as_array()
                .ok_or("Missing arguments.")?;
            assert_eq!(
                arguments
                    .iter()
                    .filter(|arg| arg.as_str() == Some("--native-engine"))
                    .count(),
                1
            );
            assert_eq!(
                arguments
                    .iter()
                    .filter(|arg| arg.as_str() == Some("--publisher-engine"))
                    .count(),
                0
            );
            assert!(
                arguments
                    .array_windows::<2>()
                    .any(|args| args[0] == "--native-row-workers" && args[1] == worker_argument)
            );
            assert!(
                arguments
                    .array_windows::<2>()
                    .any(|args| args[0] == "--bonsai-2-5" && args[1] == "pq2")
            );
            assert!(
                arguments
                    .array_windows::<2>()
                    .any(|args| args[0] == "--cpu-prefill-tokens" && args[1] == "16")
            );
            assert!(
                arguments
                    .array_windows::<2>()
                    .any(|args| args[0] == "--cpu-prefill-gdn" && args[1] == "wy-f32")
            );
            assert!(
                arguments
                    .array_windows::<2>()
                    .any(|args| args[0] == "--prompt-reuse" && args[1] == "prompt-end-and-latest")
            );
            assert!(!arguments.iter().any(|arg| arg == "--use-original-pq2"));
            assert!(!arguments.iter().any(|arg| arg == "--use-abliterate-lora"));
            assert_eq!(
                recorder
                    .events
                    .iter()
                    .filter(|event| matches!(event, Event::Inference(_)))
                    .count(),
                1
            );
        }
    }
    let mut fixture = fixture("retired-publisher")?;
    fixture.request["NativeEngine"] = json!(false);
    assert_eq!(
        plan(fixture.request).err().as_deref(),
        Some(PUBLISHER_ENGINE_RETIRED)
    );
    Ok(())
}

#[test]
fn native_runtime_preparation_uses_matching_lock_before_backend_work() -> crate::Result<()> {
    for source_broker in [false, true] {
        let mut fixture = fixture("runtime-preparation")?;
        fixture.request["NativeEngine"] = json!(true);
        if source_broker {
            fixture
                .request
                .as_object_mut()
                .ok_or("Expected request.")?
                .remove("BrokerPath");
        }
        let mut recorder = Recorder::new(fixture.root.clone());
        prepare_backend(plan(fixture.request)?, &mut recorder, &fixture.working)?;
        let Some(Event::Inference(request)) = recorder.events.first() else {
            return Err("Runtime preparation must precede speech, builds and credentials.".into());
        };
        assert_eq!(request["operation"], "inference");
        assert_eq!(request["dataDirectory"], json!(fixture.root.join("data")));
        assert_eq!(request["workingDirectory"], json!(fixture.working));
        if source_broker {
            let expected = fixture
                .root
                .join("repository")
                .join("config")
                .join("prism-inference.lock.json");
            assert_eq!(
                request
                    .get("lockPath")
                    .and_then(Value::as_str)
                    .map(Path::new),
                Some(expected.as_path())
            );
        } else {
            assert!(request.get("lockPath").is_none());
        }
        assert!(request.get("verifyOnly").is_none());
    }
    Ok(())
}

#[test]
fn failed_native_runtime_preparation_stops_before_downloads_builds_and_keys() -> crate::Result<()> {
    let mut fixture = fixture("runtime-failure")?;
    fixture.request["NativeEngine"] = json!(true);
    let mut recorder = Recorder::new(fixture.root);
    recorder.fail_inference = true;
    assert!(prepare_backend(plan(fixture.request)?, &mut recorder, &fixture.working).is_err());
    assert_eq!(recorder.events.len(), 1);
    assert!(matches!(recorder.events[0], Event::Inference(_)));
    Ok(())
}

#[test]
fn native_window_handoff_prepares_images_before_model_downloads_and_keys() -> crate::Result<()> {
    for (prebuilt_chat, prebuilt_broker) in
        [(false, false), (false, true), (true, false), (true, true)]
    {
        let mut fixture = fixture("early-images")?;
        if !prebuilt_chat {
            fixture
                .request
                .as_object_mut()
                .ok_or("Expected request.")?
                .remove("ChatPath");
        }
        if !prebuilt_broker {
            fixture
                .request
                .as_object_mut()
                .ok_or("Expected request.")?
                .remove("BrokerPath");
        }
        fixture.request["ForceBuild"] = json!(true);
        fixture.request["NativeEngine"] = json!(true);
        let plan = plan(fixture.request)?;
        let mut recorder = Recorder::new(fixture.root.clone());
        let tool = fixture.root.join("maintenance.exe");
        launch_pending(plan.request, &mut recorder, &fixture.working, &tool)?;
        let mut packages = Vec::new();
        if !prebuilt_chat {
            packages.push("bonsai-chat".into());
        }
        if !prebuilt_broker {
            packages.push("bonsai-broker".into());
        }
        let build_count = usize::from(!packages.is_empty());
        assert_eq!(recorder.events.len(), 1 + build_count);
        if build_count != 0 {
            assert_eq!(recorder.events[0], Event::Apps(packages, true));
        }
        let (_, arguments, _) = recorder.launch()?;
        assert_eq!(value_after(arguments, "--startup-tool")?, tool);
        assert_eq!(
            value_after(arguments, "--startup-data-directory")?,
            fixture.root.join("data")
        );
        let request_path = PathBuf::from(value_after(arguments, "--startup-request")?);
        let request: Request =
            serde_json::from_slice(&fs::read(request_path).map_err(|error| error.to_string())?)
                .map_err(|error| error.to_string())?;
        assert_eq!(
            request.chat_path,
            Some(fixture.root.join(if prebuilt_chat {
                "chat.exe"
            } else {
                "built-chat.exe"
            }))
        );
        assert_eq!(
            request.broker_path,
            Some(fixture.root.join(if prebuilt_broker {
                "broker.exe"
            } else {
                "built-broker.exe"
            }))
        );
        assert_eq!(request.source_built_broker, !prebuilt_broker);
        assert!(request.force_build);
        assert_eq!(
            request.working_directory.as_deref(),
            Some(fixture.working.as_path())
        );
        let mut deferred = prepare(request, true)?;
        assert!(deferred.app_packages.is_empty());
        assert_eq!(deferred.speech_service_selection, Some("All"));
        deferred.request.preparation_stage = PreparationStage::Model;
        prepare_backend(deferred, &mut recorder, &fixture.working)?;
        let Some(Event::Inference(runtime)) = recorder.events.last() else {
            return Err(
                "Model setup must still prepare the runtime without rebuilding images.".into(),
            );
        };
        assert_eq!(
            runtime.get("lockPath"),
            (!prebuilt_broker)
                .then(|| fixture
                    .root
                    .join("repository")
                    .join("config")
                    .join("prism-inference.lock.json"))
                .map(|path| json!(path))
                .as_ref()
        );
        assert_eq!(recorder.artifact_requests.len(), 1);
        assert_eq!(
            recorder
                .events
                .iter()
                .filter(|event| matches!(event, Event::Apps(..)))
                .count(),
            build_count
        );
    }
    Ok(())
}

#[test]
fn source_built_broker_provenance_is_reserved_for_owned_preparation() -> crate::Result<()> {
    let mut fixture = fixture("reserved-broker-provenance")?;
    fixture.request["SourceBuiltBroker"] = json!(true);
    assert_eq!(
        run(fixture.request),
        Err("SourceBuiltBroker is reserved for the owned chat preparation worker.".into())
    );
    Ok(())
}

#[test]
fn weight_selection_survives_deferred_json_and_emits_one_explicit_app_flag() -> crate::Result<()> {
    for variant in ["pq2", "ptq1"] {
        let mut fixture = fixture("explicit-weights")?;
        fixture.request["NativeEngine"] = json!(true);
        fixture.request["Bonsai25Variant"] = json!(variant);
        fixture.request["NoSpeechModels"] = json!(true);
        let mut recorder = Recorder::new(fixture.root.clone());
        launch_pending(
            plan(fixture.request)?.request,
            &mut recorder,
            &fixture.working,
            &fixture.root.join("maintenance.exe"),
        )?;
        let (_, arguments, _) = recorder.launch()?;
        let request_path = PathBuf::from(value_after(arguments, "--startup-request")?);
        let serialized: Value =
            serde_json::from_slice(&fs::read(request_path).map_err(|error| error.to_string())?)
                .map_err(|error| error.to_string())?;
        assert_eq!(serialized.get("Bonsai25Variant"), Some(&json!(variant)));
        let prepared = prepare_backend(plan(serialized)?, &mut recorder, &fixture.working)?;
        let args = prepared["Arguments"]
            .as_array()
            .ok_or("Missing arguments.")?;
        assert!(
            args.array_windows::<2>()
                .any(|pair| pair[0] == "--bonsai-2-5" && pair[1] == variant)
        );
        assert!(!args.iter().any(|arg| arg == "--use-repacked-ptq1"));
        assert!(!args.iter().any(|arg| arg == "--use-original-pq2"));
        assert!(!args.iter().any(|arg| arg == "--no-abliterate-lora"));
    }
    Ok(())
}

#[test]
fn deferred_preparation_never_rebuilds_running_chat_and_keeps_backend_policy() -> crate::Result<()>
{
    let mut fixture = fixture("deferred-broker")?;
    fixture
        .request
        .as_object_mut()
        .ok_or("Expected request.")?
        .remove("BrokerPath");
    fixture.request["ForceBuild"] = json!(true);
    let mut recorder = Recorder::new(fixture.root);
    let prepared = prepare_backend(plan(fixture.request)?, &mut recorder, &fixture.working)?;
    assert!(
        recorder
            .events
            .contains(&Event::Apps(vec!["bonsai-broker".into()], true))
    );
    assert!(
        recorder
            .events
            .iter()
            .all(|event| !matches!(event, Event::Launch(..)))
    );
    assert!(
        prepared["Arguments"]
            .as_array()
            .ok_or("Missing arguments.")?
            .iter()
            .any(|arg| arg == "--broker-path")
    );
    assert_eq!(
        recorder
            .events
            .iter()
            .filter(|event| matches!(event, Event::Keys(_)))
            .count(),
        2
    );
    Ok(())
}

#[test]
fn recognition_weight_edit_defaults_on_and_preserves_explicit_rollback() -> crate::Result<()> {
    for (choice, disable, edited) in [
        (None, false, true),
        (None, true, false),
        (Some(false), false, false),
        (Some(true), false, true),
    ] {
        let mut fixture = fixture("asr-weight-edit")?;
        let _cleanup = crate::fs_guard::TempDirGuard::new(fixture.root.clone());
        if let Some(enabled) = choice {
            fixture.request["AsrWeightEdit"] = json!(enabled);
        }
        fixture.request["NoAsrWeightEdit"] = json!(disable);
        fixture.request["PreparationStage"] = json!("speech");
        fixture.request["PreparedOutput"] = json!(PreparedOutput::SelectedV1);
        let request = plan(fixture.request)?.request;
        let serialized = serde_json::to_value(request).map_err(|error| error.to_string())?;
        assert_eq!(
            serialized.get("AsrWeightEdit"),
            choice.map(Value::Bool).as_ref()
        );
        let prepared = prepare_backend(
            plan(serialized)?,
            &mut Recorder::new(fixture.root.clone()),
            &fixture.working,
        )?;
        let response: PreparedResponse =
            serde_json::from_value(prepared).map_err(|error| error.to_string())?;
        let config = response.configuration_v1;
        let expected = fixture.root.join(if edited {
            "asr-decoder-mixed-q0-r1.gguf"
        } else {
            "Qwen3-ASR-1.7B-Q8_0.gguf"
        });
        assert_eq!(
            config
                .canary
                .as_ref()
                .and_then(|asr| asr.owned.as_ref())
                .map(|owned| &owned.model),
            Some(&expected)
        );
        let args = legacy_arguments(&config)?;
        assert!(
            args.array_windows::<2>()
                .any(|[name, path]| name == "--canary-model" && Path::new(path) == expected)
        );
    }
    let mut fixture = fixture("asr-weight-edit")?;
    let _cleanup = crate::fs_guard::TempDirGuard::new(fixture.root.clone());
    fixture.request["AsrWeightEdit"] = Value::Null;
    assert!(plan(fixture.request.clone()).is_err());
    fixture.request["NoAsrWeightEdit"] = json!(true);
    fixture.request["AsrWeightEdit"] = json!(true);
    assert!(plan(fixture.request).is_err());
    Ok(())
}

#[test]
fn synthesis_weight_edit_defaults_on_and_preserves_explicit_rollback() -> crate::Result<()> {
    for (choice, disable, edited) in [
        (None, false, true),
        (None, true, false),
        (Some(false), false, false),
        (Some(true), false, true),
    ] {
        let mut fixture = fixture("tts-weight-edit")?;
        let _cleanup = crate::fs_guard::TempDirGuard::new(fixture.root.clone());
        if let Some(enabled) = choice {
            fixture.request["TtsWeightEdit"] = json!(enabled);
        }
        fixture.request["NoTtsWeightEdit"] = json!(disable);
        fixture.request["PreparationStage"] = json!("speech");
        fixture.request["PreparedOutput"] = json!(PreparedOutput::SelectedV1);
        let request = plan(fixture.request)?.request;
        let serialized = serde_json::to_value(request).map_err(|error| error.to_string())?;
        assert_eq!(
            serialized.get("TtsWeightEdit"),
            choice.map(Value::Bool).as_ref()
        );
        let prepared = prepare_backend(
            plan(serialized)?,
            &mut Recorder::new(fixture.root.clone()),
            &fixture.working,
        )?;
        let response: PreparedResponse =
            serde_json::from_value(prepared).map_err(|error| error.to_string())?;
        let config = response.configuration_v1;
        let tts = config
            .tts
            .as_ref()
            .and_then(|tts| tts.owned.as_ref())
            .ok_or("Missing app-owned talker.")?;
        assert_eq!(tts.quantization, "Q8_0");
        assert_eq!(tts.no_weight_edit, !edited);
        assert_eq!(
            legacy_arguments(&config)?
                .iter()
                .any(|arg| arg == "--no-tts-weight-edit"),
            !edited
        );
    }
    let mut fixture = fixture("tts-weight-edit")?;
    let _cleanup = crate::fs_guard::TempDirGuard::new(fixture.root.clone());
    fixture.request["TtsWeightEdit"] = Value::Null;
    assert!(plan(fixture.request.clone()).is_err());
    fixture.request["TtsWeightEdit"] = json!(true);
    for (name, value) in [
        ("NoTtsWeightEdit", json!(true)),
        ("NoTts", json!(true)),
        ("NoSpeechModels", json!(true)),
        ("TtsKeyFile", json!(fixture.root.join("external.key"))),
        ("TtsQuantization", json!("Q4_K_M")),
    ] {
        let mut incompatible = fixture.request.clone();
        incompatible[name] = value;
        assert!(plan(incompatible).is_err());
    }
    Ok(())
}

#[test]
fn packaged_preparation_requires_opt_in_and_matches_legacy_model_and_speech() -> crate::Result<()> {
    for stage in ["model", "speech"] {
        let mut fixture = fixture("typed-preparation")?;
        fixture.request["PreparationStage"] = json!(stage);
        fixture.request["PreparedOutput"] = json!(PreparedOutput::AdvertisedV1);
        fixture.request["NoTtsWeightEdit"] = json!(true);
        let legacy = prepare_backend(
            plan(fixture.request.clone())?,
            &mut Recorder::new(fixture.root.clone()),
            &fixture.working,
        )?;
        assert!(legacy.get("ConfigurationV1").is_none());

        fixture.request["PreparedOutput"] = json!(PreparedOutput::SelectedV1);
        let typed = prepare_backend(
            plan(fixture.request)?,
            &mut Recorder::new(fixture.root.clone()),
            &fixture.working,
        )?;
        assert!(typed.get("Arguments").is_none());
        let prepared: PreparedResponse =
            serde_json::from_value(typed).map_err(|error| error.to_string())?;
        let prepared = prepared.configuration_v1;
        assert_eq!(legacy["Arguments"], json!(legacy_arguments(&prepared)?));
        assert_eq!(prepared.canary.is_some(), stage == "speech");
        assert_eq!(prepared.tts.is_some(), stage == "speech");
        if let Some(tts) = &prepared.tts {
            assert!(tts.owned.as_ref().is_some_and(|owned| owned.no_weight_edit));
            assert!(
                legacy_arguments(&prepared)?
                    .iter()
                    .any(|arg| arg == "--no-tts-weight-edit")
            );
        }
    }
    Ok(())
}

#[test]
fn staged_model_preparation_never_waits_for_owned_or_external_speech() -> crate::Result<()> {
    for external in [false, true] {
        let mut fixture = fixture("staged-model")?;
        fixture.request["PreparationStage"] = json!("model");
        fixture.request["NativeEngine"] = json!(true);
        fixture.request["BrokerPath"] = Value::Null;
        if external {
            fixture.request["CanaryKeyFile"] = json!(fixture.root.join("external.key"));
            fixture.request["TtsKeyFile"] = json!(fixture.root.join("external.key"));
        }
        let mut recorder = Recorder::new(fixture.root.clone());
        recorder.fail_native = true;
        let prepared = prepare_backend(plan(fixture.request)?, &mut recorder, &fixture.working)?;
        assert_eq!(recorder.events.len(), 2);
        assert!(matches!(recorder.events[0], Event::Inference(_)));
        assert_eq!(
            recorder.events[1],
            Event::Apps(vec!["bonsai-broker".into()], false)
        );
        let arguments = prepared["Arguments"]
            .as_array()
            .ok_or("Missing arguments.")?;
        assert!(
            arguments
                .iter()
                .any(|argument| argument == "--native-engine")
        );
        assert!(
            arguments
                .array_windows::<2>()
                .any(|pair| pair[0] == "--bonsai-2-5" && pair[1] == "pq2")
        );
        assert!(arguments.iter().any(|argument| argument == "--broker-path"));
        assert!(arguments.iter().all(|argument| {
            argument.as_str().is_none_or(|argument| {
                !argument.starts_with("--canary-") && !argument.starts_with("--tts-")
            })
        }));
    }
    Ok(())
}

#[test]
fn staged_speech_preparation_preserves_services_without_repeating_model_work() -> crate::Result<()>
{
    for external in [false, true] {
        let mut fixture = fixture("staged-speech")?;
        fixture.request["PreparationStage"] = json!("speech");
        fixture.request["NativeEngine"] = json!(true);
        fixture.request["ForceBuild"] = json!(true);
        if external {
            fixture.request["CanaryKeyFile"] = json!(fixture.root.join("external.key"));
            fixture.request["TtsKeyFile"] = json!(fixture.root.join("external.key"));
        }
        let mut recorder = Recorder::new(fixture.root.clone());
        recorder.fail_inference = true;
        let prepared = prepare_backend(plan(fixture.request)?, &mut recorder, &fixture.working)?;
        if external {
            assert_eq!(recorder.events.len(), 0);
        } else {
            assert_eq!(
                recorder.events,
                [
                    Event::Models("All".into(), false),
                    Event::Native("All".into(), true),
                    Event::Keys(fixture.working.join("canary-credentials")),
                    Event::Keys(fixture.working.join("tts-credentials")),
                ]
            );
        }
        let arguments = prepared["Arguments"]
            .as_array()
            .ok_or("Missing arguments.")?;
        assert!(
            arguments
                .iter()
                .any(|argument| argument == "--canary-key-file")
        );
        assert!(
            arguments
                .iter()
                .any(|argument| argument == "--tts-key-file")
        );
        assert_eq!(
            arguments
                .iter()
                .any(|argument| argument == "--canary-executable"),
            !external
        );
        assert_eq!(
            arguments
                .iter()
                .any(|argument| argument == "--tts-executable"),
            !external
        );
    }
    Ok(())
}

#[test]
fn staged_preparation_failures_stop_before_later_work() -> crate::Result<()> {
    let mut fixture = fixture("staged-failures")?;
    fixture.request["NativeEngine"] = json!(true);
    fixture.request["PreparationStage"] = json!("model");
    let mut recorder = Recorder::new(fixture.root.clone());
    recorder.fail_inference = true;
    assert!(
        prepare_backend(
            plan(fixture.request.clone())?,
            &mut recorder,
            &fixture.working
        )
        .is_err()
    );
    assert_eq!(recorder.events.len(), 1);
    assert!(matches!(recorder.events[0], Event::Inference(_)));

    fixture.request["PreparationStage"] = json!("speech");
    let mut recorder = Recorder::new(fixture.root.clone());
    recorder.fail_native = true;
    assert!(
        prepare_backend(
            plan(fixture.request.clone())?,
            &mut recorder,
            &fixture.working
        )
        .is_err()
    );
    assert_eq!(
        recorder.events,
        [
            Event::Models("All".into(), false),
            Event::Native("All".into(), false)
        ]
    );
    fixture.request["BrokerPath"] = Value::Null;
    recorder.events.clear();
    let error = prepare_backend(plan(fixture.request)?, &mut recorder, &fixture.working)
        .err()
        .ok_or("Expected missing prepared broker failure.")?;
    assert!(error.contains("prepared broker"));
    assert_eq!(recorder.events.len(), 0);
    let mut invalid = self::fixture("staged-invalid")?;
    for stage in ["model", "speech"] {
        invalid.request["PreparationStage"] = json!(stage);
        invalid.request["SpeechModelsOnly"] = json!(true);
        assert!(plan(invalid.request.clone()).is_err());
    }
    invalid.request["SpeechModelsOnly"] = json!(false);
    invalid.request["PreparationStage"] = json!("unknown");
    assert!(plan(invalid.request).is_err());
    Ok(())
}

#[test]
fn early_window_failure_retains_nonzero_exit_and_skips_backend_work() -> crate::Result<()> {
    let fixture = fixture("early-failure")?;
    let mut recorder = Recorder::new(fixture.root.clone());
    recorder.exit_code = 7;
    let error = launch_pending(
        plan(fixture.request)?.request,
        &mut recorder,
        &fixture.working,
        &fixture.root.join("maintenance.exe"),
    )
    .err()
    .ok_or("Expected native launch failure.")?;
    assert!(error.contains("exit code 7"));
    assert_eq!(recorder.events.len(), 1);
    assert!(matches!(recorder.events[0], Event::Launch(..)));
    Ok(())
}

#[test]
fn ordinary_startup_only_prepares_owned_services_and_creates_independent_keys() -> crate::Result<()>
{
    let fixture = fixture("owned")?;
    let mut recorder = Recorder::new(fixture.root.clone());
    execute(plan(fixture.request)?, &mut recorder, &fixture.working)?;
    assert!(matches!(recorder.events.first(), Some(Event::Inference(_))));
    assert_eq!(
        &recorder.events[1..5],
        &[
            Event::Models("All".into(), false),
            Event::Native("All".into(), false),
            Event::Keys(fixture.working.join("canary-credentials")),
            Event::Keys(fixture.working.join("tts-credentials")),
        ]
    );
    let (executable, arguments, working) = recorder.launch()?;
    assert_eq!(executable, fixture.root.join("chat.exe"));
    assert_eq!(working, fixture.working);
    assert_ne!(
        value_after(arguments, "--canary-key-file")?,
        value_after(arguments, "--tts-key-file")?
    );
    assert!(!arguments.iter().any(|value| value == "--use-repacked-ptq1"));
    assert!(arguments.iter().any(|value| value == "--native-engine"));
    assert!(!arguments.iter().any(|value| value == "--publisher-engine"));
    assert_eq!(value_after(arguments, "--native-row-workers")?, "4");
    assert_eq!(value_after(arguments, "--tts-quantization")?, "Q8_0");
    assert_eq!(
        value_after(arguments, "--tts-voice-model")?,
        fixture.root.join("voice.gguf").as_os_str()
    );
    Ok(())
}

#[test]
fn explicit_speech_files_and_text_only_never_build_or_download_speech() -> crate::Result<()> {
    for text_only in [false, true] {
        let mut fixture = fixture(if text_only { "text" } else { "external" })?;
        if text_only {
            fixture.request["NoSpeechModels"] = json!(true);
        } else {
            fixture.request["CanaryKeyFile"] = json!(fixture.root.join("external.key"));
            fixture.request["TtsKeyFile"] = json!(fixture.root.join("external.key"));
        }
        let mut recorder = Recorder::new(fixture.root.clone());
        execute(plan(fixture.request)?, &mut recorder, &fixture.working)?;
        assert_eq!(recorder.events.len(), 2);
        assert!(matches!(recorder.events.first(), Some(Event::Inference(_))));
        let (_, arguments, _) = recorder.launch()?;
        assert!(
            !arguments
                .iter()
                .any(|argument| argument == "--canary-executable")
        );
        assert!(
            !arguments
                .iter()
                .any(|argument| argument == "--tts-executable")
        );
        assert_eq!(
            arguments
                .iter()
                .any(|argument| argument == "--tts-key-file"),
            !text_only
        );
    }
    Ok(())
}

#[test]
fn one_owned_service_does_not_prepare_the_other_engine() -> crate::Result<()> {
    for (property, value, expected) in [
        ("NoTts", json!(true), "QwenAsr"),
        ("CanaryKeyFile", Value::Null, "QwenTts"),
    ] {
        let mut fixture = fixture(expected)?;
        fixture.request[property] = if property == "CanaryKeyFile" {
            json!(fixture.root.join("external.key"))
        } else {
            value
        };
        let mut recorder = Recorder::new(fixture.root.clone());
        execute(plan(fixture.request)?, &mut recorder, &fixture.working)?;
        assert!(matches!(recorder.events.first(), Some(Event::Inference(_))));
        assert_eq!(recorder.events[1], Event::Models(expected.into(), false));
        assert_eq!(recorder.events[2], Event::Native(expected.into(), false));
        assert_eq!(
            recorder
                .events
                .iter()
                .filter(|event| matches!(event, Event::Keys(_)))
                .count(),
            1
        );
    }
    Ok(())
}

#[test]
fn speech_models_only_fully_verifies_without_app_builds_keys_or_launch() -> crate::Result<()> {
    let mut fixture = fixture("models-only")?;
    fixture.request["SpeechModelsOnly"] = json!(true);
    fixture.request["DataDirectory"] = json!(fixture.root.join("uncreated-data"));
    let request: Request =
        serde_json::from_value(fixture.request).map_err(|error| error.to_string())?;
    let mut recorder = Recorder::new(fixture.root.clone());
    let result = execute(prepare(request, false)?, &mut recorder, &fixture.working)?;
    assert_eq!(recorder.events, [Event::Models("All".into(), true)]);
    assert_eq!(result["TotalBytes"], 1);
    assert!(fixture.root.join("uncreated-data").is_dir());
    Ok(())
}

#[test]
fn prebuilt_paths_skip_builds_and_all_profile_choices_are_forwarded() -> crate::Result<()> {
    let mut fixture = fixture("forwarded")?;
    fixture.request["AsrPath"] = json!(fixture.root.join("asr.exe"));
    fixture.request["TtsPath"] = json!(fixture.root.join("tts.exe"));
    fixture.request["TtsQuantization"] = json!("q4_k_m");
    fixture.request["TtsThreads"] = json!(10);
    fixture.request["NoDaisyRoseLora"] = json!(true);
    fixture.request["FrontendPort"] = json!(9001);
    fixture.request["BackendPort"] = json!(9002);
    fixture.request["CanaryPort"] = json!(9003);
    fixture.request["TtsPort"] = json!(9004);
    let mut recorder = Recorder::new(fixture.root.clone());
    execute(plan(fixture.request)?, &mut recorder, &fixture.working)?;
    assert!(
        !recorder
            .events
            .iter()
            .any(|event| matches!(event, Event::Apps(..) | Event::Native(..)))
    );
    let (_, arguments, _) = recorder.launch()?;
    for (option, expected) in [
        ("--tts-quantization", "Q4_K_M"),
        ("--tts-threads", "10"),
        ("--frontend-port", "9001"),
        ("--backend-port", "9002"),
        ("--canary-port", "9003"),
        ("--tts-port", "9004"),
    ] {
        assert_eq!(value_after(arguments, option)?, expected);
    }
    assert!(arguments.iter().any(|value| value == "--no-daisyrose-lora"));
    Ok(())
}

#[test]
fn missing_app_selection_and_force_build_reach_build_owners() -> crate::Result<()> {
    let mut fixture = fixture("build")?;
    fixture
        .request
        .as_object_mut()
        .ok_or("Expected request.")?
        .remove("ChatPath");
    fixture.request["ForceBuild"] = json!(true);
    let mut recorder = Recorder::new(fixture.root.clone());
    execute(plan(fixture.request)?, &mut recorder, &fixture.working)?;
    assert_eq!(
        recorder.events[2],
        Event::Apps(vec!["bonsai-chat".into()], true)
    );
    assert_eq!(recorder.events[3], Event::Native("All".into(), true));
    let (chat, arguments, _) = recorder.launch()?;
    assert_eq!(chat, fixture.root.join("built-chat.exe"));
    assert_eq!(
        value_after(arguments, "--broker-path")?,
        fixture.root.join("broker.exe").into_os_string()
    );
    Ok(())
}

#[test]
fn explicit_native_row_workers_survive_early_window_and_backend_preparation() -> crate::Result<()> {
    let mut case = fixture("native-runtime")?;
    for workers in [4, 8, 12] {
        case.request["NativeRowWorkers"] = json!(workers);
        case.request["NoSpeechModels"] = json!(true);
        let worker_text = workers.to_string();
        let mut recorder = Recorder::new(case.root.clone());
        launch_pending(
            plan(case.request.clone())?.request,
            &mut recorder,
            &case.working,
            &case.root.join("maintenance.exe"),
        )?;
        let (_, arguments, _) = recorder.launch()?;
        let request_path = PathBuf::from(value_after(arguments, "--startup-request")?);
        let request =
            serde_json::from_slice(&fs::read(request_path).map_err(|error| error.to_string())?)
                .map_err(|error| error.to_string())?;
        let deferred = prepare(request, true)?;
        assert!(deferred.request.native_engine);
        assert_eq!(deferred.request.native_row_workers, Some(workers));
        let prepared = prepare_backend(deferred, &mut recorder, &case.working)?;
        let arguments = prepared["Arguments"]
            .as_array()
            .ok_or("Missing arguments.")?;
        assert!(arguments.iter().any(|value| value == "--native-engine"));
        assert!(
            arguments
                .array_windows::<2>()
                .any(|args| args[0] == "--native-row-workers" && args[1] == worker_text)
        );
        assert!(!arguments.iter().any(|value| value == "--use-repacked-ptq1"));
    }
    let mut x1_default = fixture("x1-default")?;
    x1_default.request["NativeEngine"] = json!(true);
    let x1_plan = prepare_for_family(
        serde_json::from_value(x1_default.request.clone()).map_err(|error| error.to_string())?,
        true,
        Some(bonsai_cpu_policy::hardware::SnapdragonFamily::XElite),
    )?;
    assert_eq!(x1_plan.request.native_row_workers, Some(8));
    let x2_plan = prepare_for_family(
        serde_json::from_value(x1_default.request).map_err(|error| error.to_string())?,
        true,
        Some(bonsai_cpu_policy::hardware::SnapdragonFamily::X2EliteExtreme),
    )?;
    assert_eq!(x2_plan.request.native_row_workers, Some(8));
    Ok(())
}

#[test]
fn native_alternate_profiles_keep_verified_launch_options() -> crate::Result<()> {
    let mut case = fixture("native-alternate")?;
    case.request["NativeEngine"] = json!(true);
    case.request["Bonsai25Variant"] = json!("ptq1");
    case.request["NoSpeechModels"] = json!(true);
    let mut recorder = Recorder::new(case.root);
    let result = prepare_backend(plan(case.request)?, &mut recorder, &case.working)?;
    let args = result["Arguments"]
        .as_array()
        .ok_or("Missing launch arguments.")?;
    assert!(args.iter().any(|value| value == "--native-engine"));
    assert!(
        args.array_windows::<2>()
            .any(|pair| pair[0] == "--bonsai-2-5" && pair[1] == "ptq1")
    );
    let mut daisy_fixture = fixture("daisyrose-forwarding")?;
    let daisy_path = daisy_fixture.root.join("daisyrose-vet.gguf");
    daisy_fixture.request["NativeEngine"] = json!(true);
    daisy_fixture.request["NoSpeechModels"] = json!(true);
    daisy_fixture.request["DaisyRoseLora"] = json!(daisy_path);
    let mut daisy_recorder = Recorder::new(daisy_fixture.root.clone());
    let daisy_result = prepare_backend(
        plan(daisy_fixture.request.clone())?,
        &mut daisy_recorder,
        &daisy_fixture.working,
    )?;
    let daisy_args = daisy_result["Arguments"]
        .as_array()
        .ok_or("Missing launch arguments.")?;
    assert!(
        daisy_args
            .array_windows::<2>()
            .any(|pair| pair[0] == "--daisyrose-lora"
                && pair[1] == daisy_path.to_string_lossy().as_ref())
    );
    daisy_fixture.request["NativeEngine"] = json!(false);
    assert!(plan(daisy_fixture.request.clone()).is_err());
    daisy_fixture.request["NativeEngine"] = json!(true);
    daisy_fixture.request["NoDaisyRoseLora"] = json!(true);
    assert!(plan(daisy_fixture.request).is_err());

    let mut no_daisy = fixture("no-daisyrose-forwarding")?;
    no_daisy.request["NativeEngine"] = json!(true);
    no_daisy.request["NoSpeechModels"] = json!(true);
    no_daisy.request["NoDaisyRoseLora"] = json!(true);
    let mut no_daisy_recorder = Recorder::new(no_daisy.root.clone());
    let no_daisy_result = prepare_backend(
        plan(no_daisy.request.clone())?,
        &mut no_daisy_recorder,
        &no_daisy.working,
    )?;
    let no_daisy_args = no_daisy_result["Arguments"]
        .as_array()
        .ok_or("Missing launch arguments.")?;
    assert!(no_daisy_args.iter().any(|arg| arg == "--no-daisyrose-lora"));
    assert!(!no_daisy_args.iter().any(|arg| arg == "--daisyrose-lora"));

    let mut dir_fixture = fixture("residual-dir-forwarding")?;
    let dir_path = dir_fixture.root.join("refusal_dir_fp32.bin");
    dir_fixture.request["NativeEngine"] = json!(true);
    dir_fixture.request["NoSpeechModels"] = json!(true);
    dir_fixture.request["ResidualDirection"] = json!(dir_path);
    let mut dir_recorder = Recorder::new(dir_fixture.root.clone());
    let dir_result = prepare_backend(
        plan(dir_fixture.request.clone())?,
        &mut dir_recorder,
        &dir_fixture.working,
    )?;
    let dir_args = dir_result["Arguments"]
        .as_array()
        .ok_or("Missing launch arguments.")?;
    assert!(
        dir_args
            .array_windows::<2>()
            .any(|pair| pair[0] == "--residual-direction"
                && pair[1] == dir_path.to_string_lossy().as_ref())
    );
    dir_fixture.request["NativeEngine"] = json!(false);
    assert!(plan(dir_fixture.request.clone()).is_err());
    dir_fixture.request["NativeEngine"] = json!(true);
    dir_fixture.request["NoResidualDirection"] = json!(true);
    assert!(plan(dir_fixture.request).is_err());

    let mut no_dir = fixture("no-residual-dir-forwarding")?;
    no_dir.request["NativeEngine"] = json!(true);
    no_dir.request["NoSpeechModels"] = json!(true);
    no_dir.request["NoResidualDirection"] = json!(true);
    let mut no_dir_recorder = Recorder::new(no_dir.root.clone());
    let no_dir_result = prepare_backend(
        plan(no_dir.request.clone())?,
        &mut no_dir_recorder,
        &no_dir.working,
    )?;
    let no_dir_args = no_dir_result["Arguments"]
        .as_array()
        .ok_or("Missing launch arguments.")?;
    assert!(
        no_dir_args
            .iter()
            .any(|arg| arg == "--no-residual-direction")
    );
    assert!(!no_dir_args.iter().any(|arg| arg == "--residual-direction"));
    Ok(())
}

#[test]
fn invalid_options_reject_before_provisioning() -> crate::Result<()> {
    let fixture = fixture("invalid")?;
    for patch in [
        json!({"NativeEngine": true, "NativeRowWorkers": 2}),
        json!({"NativeEngine": true, "NativeRowWorkers": 16}),
        json!({"NativeEngine": true, "NativeRowWorkers": 0}),
        json!({"NativeEngine": true, "NativeRowWorkers": "4"}),
        json!({"NativeEngine": true, "NativeRowWorkers": 4.0}),
        json!({"NativeEngine": true, "NativeRowWorkers": null}),
        json!({"FrontendPort": 8081}),
        json!({"FrontendPort": 80}),
        json!({"CanaryPort": 5173}),
        json!({"CanaryPort": 8767}),
        json!({"SpeechModelsOnly": true, "NoSpeechModels": true}),
        json!({"NoTts": true, "TtsQuantization": "Q4_K_M"}),
        json!({"NoSpeechModels": true, "TtsThreads": 1}),
        json!({"NoTts": true, "TtsKeyFile": fixture.root.join("external.key")}),
        json!({"NoSpeechModels": true, "AsrPath": fixture.root.join("asr.exe")}),
        json!({"TtsThreads": 257}),
        json!({"ChatPath": fixture.root.join("external.key")}),
        json!({"DataDirectory": "relative-data"}),
        json!({"CanaryKeyFile": fixture.root.join("missing-key")}),
    ] {
        let mut request = fixture.request.clone();
        for (key, value) in patch.as_object().ok_or("Expected patch.")? {
            request[key] = value.clone();
        }
        assert!(plan(request).is_err(), "Accepted invalid options: {patch}");
    }
    let mut unknown = fixture.request.clone();
    unknown["ArbitraryRuntimeArguments"] = json!("--unsafe");
    assert!(serde_json::from_value::<Request>(unknown).is_err());
    let request = serde_json::from_value(fixture.request).map_err(|error| error.to_string())?;
    assert!(prepare(request, false).is_err());
    Ok(())
}

#[test]
fn automatic_setup_accepts_fresh_data_and_preserves_every_explicit_model_choice()
-> crate::Result<()> {
    let mut fixture = fixture("automatic-fresh-setup")?;
    let data = fixture.root.join("new-data-folder");
    fixture.request["DataDirectory"] = json!(data);
    fixture.request["NoSpeechModels"] = json!(true);
    fixture.request["PreparationStage"] = json!("model");
    assert!(!data.exists());
    for variant in ["pq2", "ptq1"] {
        fixture.request["Bonsai25Variant"] = json!(variant);
        let mut recorder = Recorder::new(fixture.root.clone());
        execute(
            plan(fixture.request.clone())?,
            &mut recorder,
            &fixture.working,
        )?;
        assert!(data.is_dir());
        assert_eq!(recorder.artifact_requests.len(), 1);
        let setup = &recorder.artifact_requests[0];
        assert_eq!(setup["DataDirectory"], json!(data));
        assert_eq!(setup["Bonsai25Variant"], variant);
        assert!(setup.get("LockPath").is_none());
        let (_, arguments, _) = recorder.launch()?;
        assert!(
            arguments
                .iter()
                .any(|argument| argument == "--native-engine")
        );
        assert!(
            !arguments
                .iter()
                .any(|argument| argument == "--publisher-engine")
        );
        assert!(
            arguments
                .array_windows::<2>()
                .any(|args| args[0] == "--bonsai-2-5" && args[1] == variant)
        );
    }
    fs::remove_dir_all(fixture.root).map_err(|error| error.to_string())
}

#[test]
fn automatic_setup_failure_never_hands_off_to_broker_or_speech() -> crate::Result<()> {
    let mut fixture = fixture("automatic-setup-failure")?;
    for variant in ["pq2", "ptq1"] {
        fixture.request["Bonsai25Variant"] = json!(variant);
        let mut recorder = Recorder::new(fixture.root.clone());
        recorder.artifact_error = Some("Model download interrupted; partial retained.");
        let result = execute(
            plan(fixture.request.clone())?,
            &mut recorder,
            &fixture.working,
        );
        assert_eq!(
            result,
            Err("Model download interrupted; partial retained.".into())
        );
        assert_eq!(recorder.artifact_requests.len(), 1);
        assert!(recorder.launch().is_err());
        assert!(
            recorder
                .events
                .iter()
                .all(|event| matches!(event, Event::Inference(_)))
        );
    }
    fs::remove_dir_all(fixture.root).map_err(|error| error.to_string())
}

#[test]
fn speech_preparation_and_early_window_never_repeat_model_setup() -> crate::Result<()> {
    let mut fixture = fixture("automatic-setup-boundaries")?;
    let mut recorder = Recorder::new(fixture.root.clone());
    launch_pending(
        plan(fixture.request.clone())?.request,
        &mut recorder,
        &fixture.working,
        &fixture.root.join("tools.exe"),
    )?;
    assert_eq!(recorder.artifact_requests, Vec::<Value>::new());

    fixture.request["PreparationStage"] = json!("speech");
    let mut recorder = Recorder::new(fixture.root.clone());
    prepare_backend(
        plan(fixture.request.clone())?,
        &mut recorder,
        &fixture.working,
    )?;
    assert_eq!(recorder.artifact_requests, Vec::<Value>::new());
    assert!(
        recorder
            .events
            .iter()
            .all(|event| !matches!(event, Event::Inference(_)))
    );

    fixture.request["PreparationStage"] = json!("all");
    fixture.request["SpeechModelsOnly"] = json!(true);
    let mut recorder = Recorder::new(fixture.root.clone());
    prepare_backend(plan(fixture.request)?, &mut recorder, &fixture.working)?;
    assert_eq!(recorder.artifact_requests, Vec::<Value>::new());
    assert!(recorder.launch().is_err());
    assert_eq!(recorder.events, [Event::Models("All".into(), true)]);
    fs::remove_dir_all(fixture.root).map_err(|error| error.to_string())
}

#[test]
fn build_failure_and_nonzero_app_exit_remain_errors() -> crate::Result<()> {
    let fixture = fixture("failure")?;
    let mut recorder = Recorder::new(fixture.root.clone());
    recorder.fail_native = true;
    assert!(
        execute(
            plan(fixture.request.clone())?,
            &mut recorder,
            &fixture.working
        )
        .is_err()
    );
    assert!(recorder.launch().is_err());
    let mut recorder = Recorder::new(fixture.root);
    recorder.exit_code = 7;
    let error = execute(plan(fixture.request)?, &mut recorder, &fixture.working)
        .err()
        .ok_or("Expected app exit failure.")?;
    assert!(error.contains("exit code 7"));
    Ok(())
}

#[test]
fn graphics_backend_selection_is_explicit_and_scoped_to_the_chat_child() -> crate::Result<()> {
    let fixture = fixture("graphics-backend")?;
    for backend in [None, Some("dx12"), Some("vulkan"), Some("gl")] {
        let mut request = fixture.request.clone();
        if let Some(backend) = backend {
            request["GraphicsBackend"] = json!(backend);
        }
        let plan = plan(request)?;
        let mut recorder = Recorder::new(fixture.root.clone());
        launch_pending(
            plan.request,
            &mut recorder,
            &fixture.working,
            &fixture.root.join("tools.exe"),
        )?;
        let (_, arguments, _) = recorder.launch()?;
        let startup = PathBuf::from(value_after(arguments, "--startup-request")?);
        let serialized: Value =
            serde_json::from_slice(&fs::read(startup).map_err(|error| error.to_string())?)
                .map_err(|error| error.to_string())?;
        assert_eq!(serialized["GraphicsBackend"], json!(backend));
        let expected: BTreeMap<String, String> = backend
            .map(|value| (String::from("WGPU_BACKEND"), String::from(value)))
            .into_iter()
            .collect();
        assert!(recorder.events.iter().any(|event| {
            matches!(event, Event::Launch(_, _, _, environment) if environment == &expected)
        }));
    }
    Ok(())
}

#[test]
fn graphics_backend_selection_rejects_unsupported_values_before_startup() -> crate::Result<()> {
    let fixture = fixture("invalid-graphics-backend")?;
    for backend in [
        json!(""),
        json!("metal"),
        json!("dx12,vulkan"),
        json!("DX12"),
        json!(false),
        json!(1),
    ] {
        let mut request = fixture.request.clone();
        request["GraphicsBackend"] = backend;
        assert!(plan(request).is_err());
    }
    Ok(())
}

#[test]
fn renderer_staging_failure_guidance_requires_the_recorded_panic() {
    for stage in ["index", "vertex"] {
        let log = format!(
            "thread 'main' panicked at C:\\registry\\egui-wgpu-0.37.0\\src\\renderer.rs:1033:17:\nFailed to create staging buffer for {stage} data."
        );
        let guidance = graphics_failure_guidance(101, &log);
        assert!(guidance.is_some_and(|value| value.contains("WGPU_BACKEND")));
        assert!(graphics_failure_guidance(1, &log).is_none());
    }
    for log in [
        "thread 'main' panicked at src/model.rs:10:1: unknown model error",
        "Failed to create staging buffer for index data.",
        "egui-wgpu-0.37.0 renderer.rs:1033 another error",
    ] {
        assert!(graphics_failure_guidance(101, log).is_none());
    }
}

#[test]
fn renderer_guidance_uses_only_the_selected_adapter_record() -> crate::Result<()> {
    let panic =
        "egui-wgpu-0.37.0 renderer.rs:1033:17:\nFailed to create staging buffer for index data.";
    for (backend, selected, alternative) in [
        ("Vulkan", "Vulkan was selected", "WGPU_BACKEND='dx12'"),
        ("Dx12", "DX12 was selected", "WGPU_BACKEND='vulkan'"),
    ] {
        let adapter = json!({
            "kind": "bonsai-chat-graphics", "stage": "adapter-selected", "backend": backend,
        });
        let log = format!("{adapter}\n{{malformed diagnostic\n{panic}");
        let guidance = graphics_failure_guidance(101, &log).ok_or("Missing graphics guidance.")?;
        assert!(guidance.contains(selected));
        assert!(guidance.contains(alternative));
        assert!(!guidance.contains("or 'vulkan'"));
    }
    for unrelated in [
        json!({"kind": "other", "stage": "adapter-selected", "backend": "Vulkan"}),
        json!({"kind": "bonsai-chat-graphics", "stage": "device-lost", "backend": "Vulkan"}),
    ] {
        let guidance = graphics_failure_guidance(101, &format!("{unrelated}\n{panic}"))
            .ok_or("Missing graphics guidance.")?;
        assert!(!guidance.contains("was selected"));
    }
    Ok(())
}

#[test]
fn cpu_prefill_tokens_validate_and_forward_in_chat_launch() -> crate::Result<()> {
    for tokens in [8_u8, 16, 32, 64] {
        let mut f = fixture(&format!("prefill-{tokens}"))?;
        f.request["NativeEngine"] = json!(true);
        f.request["NoSpeechModels"] = json!(true);
        f.request["CpuPrefillTokens"] = json!(tokens);
        let mut recorder = Recorder::new(f.root);
        let result = prepare_backend(plan(f.request)?, &mut recorder, &f.working)?;
        let args = result["Arguments"]
            .as_array()
            .ok_or("Missing launch arguments.")?;
        let token_text = tokens.to_string();
        assert!(
            args.windows(2)
                .any(|pair| pair[0] == "--cpu-prefill-tokens" && pair[1] == token_text)
        );
    }
    let bad_fixture = fixture("invalid-prefill")?;
    for patch in [
        json!({"NativeEngine": false, "CpuPrefillTokens": 8}),
        json!({"NativeEngine": true, "CpuPrefillTokens": 4}),
        json!({"NativeEngine": true, "CpuPrefillTokens": 128}),
        json!({"NativeEngine": true, "CpuPrefillTokens": "8"}),
        json!({"NativeEngine": true, "CpuPrefillTokens": null}),
    ] {
        let mut request = bad_fixture.request.clone();
        if let (Some(target), Some(patch_obj)) = (request.as_object_mut(), patch.as_object()) {
            for (k, v) in patch_obj {
                target.insert(k.clone(), v.clone());
            }
        }
        assert!(plan(request).is_err());
    }
    Ok(())
}

#[test]
fn session_options_0_1_32_validate_and_forward_in_chat_launch() -> crate::Result<()> {
    let mut gdn_fixture = fixture("session-0-1-32-gdn")?;
    gdn_fixture.request["NativeEngine"] = json!(true);
    gdn_fixture.request["NoSpeechModels"] = json!(true);
    gdn_fixture.request["RequireBrokerPipe"] = json!(true);
    gdn_fixture.request["PromptReuse"] = json!("prompt-end-and-latest");
    gdn_fixture.request["PromptReuseCheckpoints"] = json!(4);
    gdn_fixture.request["PromptReuseCheckpointBytes"] = json!(134_217_728);
    gdn_fixture.request["KvCache"] = json!("f16");
    gdn_fixture.request["CpuPrefillTokens"] = json!(16);
    gdn_fixture.request["CpuPrefillGdn"] = json!("wy-f32");
    gdn_fixture.request["CpuFamily"] = json!("x1");
    let mut recorder = Recorder::new(gdn_fixture.root);
    let result = prepare_backend(
        plan(gdn_fixture.request)?,
        &mut recorder,
        &gdn_fixture.working,
    )?;
    let args = result["Arguments"]
        .as_array()
        .ok_or("Missing launch arguments.")?;
    assert!(args.iter().any(|item| item == "--require-broker-pipe"));
    for [flag, value] in [
        ["--native-row-workers", "8"],
        ["--cpu-family", "x1"],
        ["--prompt-reuse", "prompt-end-and-latest"],
        ["--prompt-reuse-checkpoints", "4"],
        ["--prompt-reuse-checkpoint-bytes", "134217728"],
        ["--kv-cache", "f16"],
        ["--cpu-prefill-tokens", "16"],
        ["--cpu-prefill-gdn", "wy-f32"],
    ] {
        assert!(
            args.windows(2)
                .any(|pair| pair[0] == flag && pair[1] == value),
            "missing [{flag}, {value}] in {args:?}"
        );
    }

    let mut spec_fixture = fixture("session-0-1-32-spec")?;
    spec_fixture.request["NativeEngine"] = json!(true);
    spec_fixture.request["NoSpeechModels"] = json!(true);
    spec_fixture.request["CpuPrefillTokens"] = json!(16);
    spec_fixture.request["SpecType"] = json!("suffix");
    spec_fixture.request["DraftMax"] = json!(6);
    spec_fixture.request["CpuFamily"] = json!("x2");
    let mut spec_recorder = Recorder::new(spec_fixture.root);
    let spec_result = prepare_backend(
        plan(spec_fixture.request)?,
        &mut spec_recorder,
        &spec_fixture.working,
    )?;
    let spec_args = spec_result["Arguments"]
        .as_array()
        .ok_or("Missing launch arguments.")?;
    for [flag, value] in [
        ["--native-row-workers", "8"],
        ["--cpu-family", "x2"],
        ["--cpu-prefill-tokens", "16"],
        ["--spec-type", "suffix"],
        ["--draft-max", "6"],
    ] {
        assert!(
            spec_args
                .windows(2)
                .any(|pair| pair[0] == flag && pair[1] == value),
            "missing [{flag}, {value}] in {spec_args:?}"
        );
    }

    assert!(!spec_args.iter().any(|arg| arg == "--cpu-prefill-gdn"));
    assert!(!spec_args.iter().any(|arg| arg == "--prompt-reuse"));

    // Bug C fixed: `wy-f32` admits omitted `KvCache` (default `rsq4`) as well as
    // `f16`, `rsq4`, `rsq4kvf`, and `rsq4k3v`.
    for kv in [
        None,
        Some("f16"),
        Some("rsq4"),
        Some("rsq4kvf"),
        Some("rsq4k3v"),
    ] {
        let mut wy_fixture = fixture("wy-f32-kv")?;
        wy_fixture.request["NativeEngine"] = json!(true);
        wy_fixture.request["NoSpeechModels"] = json!(true);
        wy_fixture.request["CpuPrefillTokens"] = json!(16);
        wy_fixture.request["CpuPrefillGdn"] = json!("wy-f32");
        if let Some(kv) = kv {
            wy_fixture.request["KvCache"] = json!(kv);
        }
        let mut wy_recorder = Recorder::new(wy_fixture.root);
        let wy_result = prepare_backend(
            plan(wy_fixture.request)?,
            &mut wy_recorder,
            &wy_fixture.working,
        )?;
        let wy_args = wy_result["Arguments"]
            .as_array()
            .ok_or("Missing launch arguments.")?;
        assert!(
            wy_args
                .windows(2)
                .any(|pair| pair[0] == "--cpu-prefill-gdn" && pair[1] == "wy-f32")
        );
    }

    // Explicit overrides (`--prompt-reuse disabled`, `--cpu-prefill-gdn sequential`,
    // `--cpu-prefill-tokens 8`) suppress fast TTFT defaults across deferred JSON.
    let mut override_fixture = fixture("fast-ttft-override")?;
    override_fixture.request["NativeEngine"] = json!(true);
    override_fixture.request["NoSpeechModels"] = json!(true);
    override_fixture.request["PromptReuse"] = json!("disabled");
    override_fixture.request["CpuPrefillTokens"] = json!(8);
    override_fixture.request["CpuPrefillGdn"] = json!("sequential");
    let mut override_recorder = Recorder::new(override_fixture.root.clone());
    launch_pending(
        plan(override_fixture.request)?.request,
        &mut override_recorder,
        &override_fixture.working,
        &override_fixture.root.join("maintenance.exe"),
    )?;
    let (_, launch_args, _) = override_recorder.launch()?;
    let startup_path = PathBuf::from(value_after(launch_args, "--startup-request")?);
    let startup_req: Request =
        serde_json::from_slice(&fs::read(startup_path).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
    let override_prepared = prepare_backend(
        prepare(startup_req, true)?,
        &mut override_recorder,
        &override_fixture.working,
    )?;
    let override_args = override_prepared["Arguments"]
        .as_array()
        .ok_or("Missing launch arguments.")?;
    assert!(!override_args.iter().any(|arg| arg == "--prompt-reuse"));
    assert!(
        override_args
            .windows(2)
            .any(|pair| pair[0] == "--cpu-prefill-tokens" && pair[1] == "8")
    );
    assert!(
        override_args
            .windows(2)
            .any(|pair| pair[0] == "--cpu-prefill-gdn" && pair[1] == "sequential")
    );

    let bad_fixture = fixture("session-0-1-32-invalid")?;
    for patch in [
        json!({"NativeEngine": false, "RequireBrokerPipe": true}),
        json!({"NativeEngine": true, "PromptReuse": "disabled", "PromptReuseCheckpoints": 2}),
        json!({"NativeEngine": true, "PromptReuse": "latest", "PromptReuseCheckpoints": 9}),
        json!({"NativeEngine": true, "PromptReuse": "latest", "PromptReuseCheckpointBytes": 0}),
        json!({"NativeEngine": true, "CpuPrefillGdn": "wy-f32"}),
        json!({"NativeEngine": true, "DraftMax": 4}),
        json!({"NativeEngine": true, "SpecType": "none", "DraftMax": 4}),
        json!({"NativeEngine": true, "SpecType": "suffix"}),
        json!({"NativeEngine": true, "CpuFamily": "x3"}),
        json!({"NativeEngine": false, "CpuFamily": "x2"}),
    ] {
        let mut request = bad_fixture.request.clone();
        if let (Some(target), Some(patch_obj)) = (request.as_object_mut(), patch.as_object()) {
            for (k, v) in patch_obj {
                target.insert(k.clone(), v.clone());
            }
        }
        assert!(plan(request).is_err(), "expected rejection for {patch}");
    }
    let mut coexist_request = bad_fixture.request.clone();
    if let Some(target) = coexist_request.as_object_mut() {
        for (k, v) in [
            ("NativeEngine", json!(true)),
            ("CpuPrefillTokens", json!(16)),
            ("KvCache", json!("f16")),
            ("CpuPrefillGdn", json!("wy-f32")),
            ("SpecType", json!("suffix")),
        ] {
            target.insert(k.to_owned(), v);
        }
    }
    assert_eq!(
        plan(coexist_request).is_ok(),
        crate::chat_launch::pinned_prism_version_supports_v0_1_50()
    );
    Ok(())
}

#[test]
fn sandbox_preflight_stops_before_downloads_and_formats_reboot_and_update_guidance()
-> crate::Result<()> {
    let unsupported = std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "native PSEC containment: API set is not implemented",
    );
    let reboot = sandbox_preflight_error(&unsupported, true);
    assert!(reboot.contains("Windows sandbox"));
    assert!(reboot.contains("restart is pending"));
    assert!(reboot.contains("No model files were downloaded"));

    let offline = sandbox_preflight_error(&unsupported, false);
    assert!(offline.contains("PSEC 1.1"));
    assert!(offline.contains("Windows Update"));
    assert!(!offline.contains("loopback"));

    let env_error = std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        "sandbox launch rejects inherited credential environment variables",
    );
    let env_message = sandbox_preflight_error(&env_error, false);
    assert!(env_message.contains("inherited service credentials"));

    struct FailingSandbox(Recorder);

    impl LaunchOperations for FailingSandbox {
        fn check_sandbox(&mut self, _request: &Request) -> crate::Result<()> {
            Err(
                "Required Windows sandbox (PSEC 1.1) is unavailable because a Windows Update restart is pending."
                    .into(),
            )
        }
        fn prepare_model_artifacts(
            &mut self,
            request: &Request,
            working: &Path,
        ) -> crate::Result<()> {
            self.0.prepare_model_artifacts(request, working)
        }
        fn prepare_inference_runtime(
            &mut self,
            request: &Request,
            working: &Path,
        ) -> crate::Result<()> {
            self.0.prepare_inference_runtime(request, working)
        }
        fn prepare_speech_models(
            &mut self,
            request: &Request,
            model: &str,
            working: &Path,
        ) -> crate::Result<Value> {
            self.0.prepare_speech_models(request, model, working)
        }
        fn build_chat_apps(
            &mut self,
            request: &Request,
            packages: &[&str],
            working: &Path,
        ) -> crate::Result<Value> {
            self.0.build_chat_apps(request, packages, working)
        }
        fn build_speech_services(
            &mut self,
            request: &Request,
            model: &str,
            working: &Path,
        ) -> crate::Result<Value> {
            self.0.build_speech_services(request, model, working)
        }
        fn create_frontend_key(&mut self, parent: &Path) -> crate::Result<PathBuf> {
            self.0.create_frontend_key(parent)
        }
        fn launch(
            &mut self,
            executable: &Path,
            arguments: &[OsString],
            working: &Path,
            environment: &BTreeMap<String, String>,
        ) -> crate::Result<u32> {
            <Recorder as LaunchOperations>::launch(
                &mut self.0,
                executable,
                arguments,
                working,
                environment,
            )
        }
    }

    let setup_fixture = fixture("sandbox-preflight")?;
    let mut recorder = FailingSandbox(Recorder::new(setup_fixture.root));
    let result = prepare_backend(
        plan(setup_fixture.request)?,
        &mut recorder,
        &setup_fixture.working,
    );
    assert!(result.is_err_and(|error| error.contains("restart is pending")));
    assert!(recorder.0.events.is_empty());
    assert!(recorder.0.artifact_requests.is_empty());
    Ok(())
}

#[test]
fn packaged_launch_leaves_cached_daisyrose_selection_to_broker() -> crate::Result<()> {
    let fixture = fixture("cached-daisyrose")?;
    let mut request: Request =
        serde_json::from_value(fixture.request).map_err(|error| error.to_string())?;
    let variant = bonsai_cpu_policy::Bonsai25Variant::Pq2;
    request.native_engine = true;
    request.bonsai25_variant = Some(variant);

    let lock = bonsai_cpu_policy::parse_daisyrose_lora_lock(include_str!(
        "../../../../config/daisyrose-lora.lock.json"
    ))?;
    let adapters = request.data_directory.join("adapters").join(lock.sha256);
    fs::create_dir_all(&adapters).map_err(|error| error.to_string())?;
    let cached = adapters.join("daisyrose-npu-r16-drw1.gguf");
    fs::write(&cached, b"unverified cached adapter").map_err(|error| error.to_string())?;
    let prepared = prepared_configuration(&request, None, false, false, &fixture.working)?;
    let arguments = legacy_arguments(&prepared.configuration_v1)?;
    assert!(
        arguments
            .array_windows::<2>()
            .any(|pair| pair[0] == "--bonsai-2-5" && pair[1] == "pq2")
    );
    assert!(!arguments.iter().any(|value| value == "--daisyrose-lora"));

    fs::remove_dir_all(fixture.root).map_err(|error| error.to_string())
}

#[test]
fn nariq_chat_request_validates_conflicts_and_wires_arguments_with_daisyrose() -> crate::Result<()>
{
    let fixture = fixture("nariq-chat-args")?;
    for placement in ["vulkan", "composite"] {
        let mut vulkan_payload = fixture.request.clone();
        vulkan_payload["NativeEngine"] = serde_json::json!(true);
        vulkan_payload["NariqVariant"] = serde_json::json!("2.5bpw");
        vulkan_payload["Placement"] = serde_json::json!(placement);
        assert!(plan(vulkan_payload).is_err());
    }

    let mut nariq_poll: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    nariq_poll.nariq_variant = Some(bonsai_cpu_policy::NariqVariant::Bpw2_5);
    nariq_poll.hexagon_poll_ms = Some(10);
    assert_eq!(
        nariq_poll.validate_native_runtime(None),
        Err("HexagonPollMs cannot be combined with NariqVariant.".into())
    );

    let mut poll_req: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    poll_req.placement = Some(Placement::Composite);
    poll_req.hexagon_poll_ms = Some(250);
    poll_req.validate_native_runtime(None)?;
    let poll_prepared = prepared_configuration(&poll_req, None, false, false, &fixture.working)?;
    assert_eq!(poll_prepared.configuration_v1.hexagon_poll_ms, Some(250));
    let poll_rendered = legacy_arguments(&poll_prepared.configuration_v1)?;
    assert!(
        poll_rendered
            .windows(2)
            .any(|w| w == ["--hexagon-poll-ms", "250"])
    );

    let mut req: Request = serde_json::from_value(fixture.request).map_err(|e| e.to_string())?;
    req.nariq_variant = Some(bonsai_cpu_policy::NariqVariant::Bpw2_5);
    let daisy = fixture.root.join("daisyrose.gguf");
    req.daisyrose_lora = Some(daisy);
    req.validate_native_runtime(None)?;

    let prepared = prepared_configuration(&req, None, false, false, &fixture.working)?;
    let rendered = legacy_arguments(&prepared.configuration_v1)?;
    assert!(rendered.windows(2).any(|w| w == ["--nariq", "2.5bpw"]));
    assert!(rendered.contains(&"--no-mmproj".to_owned()));
    assert!(rendered.iter().any(|a| a == "--daisyrose-lora"));
    assert!(
        !rendered
            .iter()
            .any(|a| a == "--use-original-pq2" || a == "--use-repacked-ptq1")
    );

    fs::remove_dir_all(fixture.root).map_err(|error| error.to_string())
}

#[test]
fn bonsai25_chat_request_allows_mmproj_composite_and_explicit_daisyrose() -> crate::Result<()> {
    let fixture = fixture("bonsai25-chat-args")?;
    let mut conflict_nariq: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    conflict_nariq.native_engine = true;
    conflict_nariq.nariq_variant = Some(bonsai_cpu_policy::NariqVariant::Bpw2_5);
    conflict_nariq.bonsai25_variant = Some(bonsai_cpu_policy::Bonsai25Variant::Pq2);
    assert!(conflict_nariq.validate_native_runtime(None).is_err());

    let mut req: Request = serde_json::from_value(fixture.request).map_err(|e| e.to_string())?;
    req.native_engine = true;
    req.bonsai25_variant = Some(bonsai_cpu_policy::Bonsai25Variant::Ptq1);
    req.placement = Some(Placement::Auto);
    let daisy = fixture.root.join("daisyrose.gguf");
    req.daisyrose_lora = Some(daisy);
    req.validate_native_runtime(None)?;

    let prepared = prepared_configuration(&req, None, false, false, &fixture.working)?;
    let rendered = legacy_arguments(&prepared.configuration_v1)?;
    assert!(rendered.windows(2).any(|w| w == ["--bonsai-2-5", "ptq1"]));
    assert!(!rendered.contains(&"--use-abliterate-lora".to_owned()));
    assert!(!rendered.contains(&"--no-abliterate-lora".to_owned()));
    assert!(!rendered.contains(&"--no-mmproj".to_owned()));
    assert!(rendered.iter().any(|a| a == "--daisyrose-lora"));
    assert!(
        !rendered
            .iter()
            .any(|a| a == "--use-original-pq2" || a == "--use-repacked-ptq1")
    );

    fs::remove_dir_all(fixture.root).map_err(|error| error.to_string())
}

#[test]
fn dynamic_first_load_selects_ptq1_under_memory_constraint_and_preserves_cache_or_overrides()
-> crate::Result<()> {
    use bonsai_cpu_policy::{Bonsai25MemorySnapshot, Bonsai25Variant};

    const GIB: u64 = 1024 * 1024 * 1024;
    let healthy = Some(Bonsai25MemorySnapshot {
        total_physical_bytes: 32 * GIB,
        available_physical_bytes: 20 * GIB,
    });
    let constrained_16g = Some(Bonsai25MemorySnapshot {
        total_physical_bytes: 16 * GIB,
        available_physical_bytes: 15 * GIB,
    });
    let constrained_32g = Some(Bonsai25MemorySnapshot {
        total_physical_bytes: 32 * GIB,
        available_physical_bytes: 11 * GIB,
    });

    // Helper returning the resolved variant, deferred JSON field, and `--bonsai-2-5` arg.
    let resolve_case = |name: &str,
                        memory: Option<Bonsai25MemorySnapshot>,
                        explicit: Option<&str>,
                        seed_files: &[Bonsai25Variant],
                        use_partial: bool|
     -> crate::Result<(Bonsai25Variant, String, Vec<String>)> {
        let mut fixture = fixture(name)?;
        fixture.request["NativeEngine"] = json!(true);
        fixture.request["NoSpeechModels"] = json!(true);
        if let Some(variant) = explicit {
            fixture.request["Bonsai25Variant"] = json!(variant);
        }
        let data_dir = fixture.root.join("data");
        for &variant in seed_files {
            let artifact = bonsai_cpu_policy::bonsai25_model_artifact(&data_dir, variant)?;
            let target = if use_partial {
                artifact.path.with_added_extension("partial")
            } else {
                artifact.path
            };
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
            fs::write(&target, b"placeholder").map_err(|error| error.to_string())?;
        }
        let req: Request =
            serde_json::from_value(fixture.request).map_err(|error| error.to_string())?;
        let plan = prepare_for_host(req, true, None, memory)?;
        let selected = plan
            .request
            .bonsai25_variant
            .ok_or("Missing resolved Bonsai25Variant.")?;
        let mut recorder = Recorder::new(fixture.root.clone());
        launch_pending(
            plan.request,
            &mut recorder,
            &fixture.working,
            &fixture.root.join("maintenance.exe"),
        )?;
        let (_, arguments, _) = recorder.launch()?;
        let request_path = PathBuf::from(value_after(arguments, "--startup-request")?);
        let serialized: Value =
            serde_json::from_slice(&fs::read(request_path).map_err(|error| error.to_string())?)
                .map_err(|error| error.to_string())?;
        let json_variant = serialized["Bonsai25Variant"]
            .as_str()
            .ok_or("Missing serialized Bonsai25Variant.")?
            .to_owned();
        let prepared = prepare_backend(
            prepare_for_host(
                serde_json::from_value(serialized).map_err(|error| error.to_string())?,
                true,
                None,
                healthy,
            )?,
            &mut recorder,
            &fixture.working,
        )?;
        let args = prepared["Arguments"]
            .as_array()
            .ok_or("Missing arguments.")?
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect::<Vec<_>>();
        fs::remove_dir_all(fixture.root).map_err(|error| error.to_string())?;
        Ok((selected, json_variant, args))
    };

    // First load on super-constrained hosts picks PTQ1 and locks it into serialized startup JSON.
    for (label, memory) in [
        ("dyn-first-16g", constrained_16g),
        ("dyn-first-32g-low", constrained_32g),
    ] {
        let (selected, serialized, args) = resolve_case(label, memory, None, &[], false)?;
        assert_eq!(selected, Bonsai25Variant::Ptq1);
        assert_eq!(serialized, "ptq1");
        assert!(args.windows(2).any(|w| w == ["--bonsai-2-5", "ptq1"]));
    }

    // First load on healthy 32 GiB host keeps PQ2.
    let (selected, serialized, args) =
        resolve_case("dyn-first-healthy", healthy, None, &[], false)?;
    assert_eq!(selected, Bonsai25Variant::Pq2);
    assert_eq!(serialized, "pq2");
    assert!(args.windows(2).any(|w| w == ["--bonsai-2-5", "pq2"]));

    // Single-variant cache stickiness (final .gguf and active .partial).
    for use_partial in [false, true] {
        let (pq2_sticky, _, _) = resolve_case(
            "dyn-sticky-pq2",
            constrained_16g,
            None,
            &[Bonsai25Variant::Pq2],
            use_partial,
        )?;
        assert_eq!(pq2_sticky, Bonsai25Variant::Pq2);

        let (ptq1_sticky, _, _) = resolve_case(
            "dyn-sticky-ptq1",
            healthy,
            None,
            &[Bonsai25Variant::Ptq1],
            use_partial,
        )?;
        assert_eq!(ptq1_sticky, Bonsai25Variant::Ptq1);
    }

    // Dual-variant cache dynamically switches based on current memory constraint.
    let (dual_constrained, _, _) = resolve_case(
        "dyn-dual-low",
        constrained_32g,
        None,
        &[Bonsai25Variant::Pq2, Bonsai25Variant::Ptq1],
        false,
    )?;
    assert_eq!(dual_constrained, Bonsai25Variant::Ptq1);
    let (dual_healthy, _, _) = resolve_case(
        "dyn-dual-high",
        healthy,
        None,
        &[Bonsai25Variant::Pq2, Bonsai25Variant::Ptq1],
        false,
    )?;
    assert_eq!(dual_healthy, Bonsai25Variant::Pq2);

    // Explicit overrides always win regardless of RAM constraint.
    let (explicit_pq2, _, _) =
        resolve_case("dyn-explicit-pq2", constrained_16g, Some("pq2"), &[], false)?;
    assert_eq!(explicit_pq2, Bonsai25Variant::Pq2);
    let (explicit_ptq1, _, _) =
        resolve_case("dyn-explicit-ptq1", healthy, Some("ptq1"), &[], false)?;
    assert_eq!(explicit_ptq1, Bonsai25Variant::Ptq1);

    Ok(())
}

#[test]
fn staged_model_with_prebuilt_binaries_enters_inference_and_artifacts() -> crate::Result<()> {
    struct StageSpy {
        inner: Recorder,
        runtime_and_build_calls: usize,
        inference_and_artifacts_calls: Vec<(bool, bool)>,
    }

    impl LaunchOperations for StageSpy {
        fn prepare_model_artifacts(
            &mut self,
            request: &Request,
            working: &Path,
        ) -> crate::Result<()> {
            self.inner.prepare_model_artifacts(request, working)
        }
        fn prepare_inference_runtime(
            &mut self,
            request: &Request,
            working: &Path,
        ) -> crate::Result<()> {
            self.inner.prepare_inference_runtime(request, working)
        }
        fn prepare_runtime_and_model_artifacts(
            &mut self,
            request: &Request,
            working: &Path,
            prepare_runtime: bool,
            prepare_artifacts: bool,
        ) -> crate::Result<()> {
            self.inference_and_artifacts_calls
                .push((prepare_runtime, prepare_artifacts));
            if prepare_runtime {
                self.inner.prepare_inference_runtime(request, working)?;
            }
            if prepare_artifacts {
                self.inner.prepare_model_artifacts(request, working)?;
            }
            Ok(())
        }
        fn prepare_runtime_and_build_apps(
            &mut self,
            request: &Request,
            packages: &[&str],
            working: &Path,
        ) -> crate::Result<Option<Value>> {
            self.runtime_and_build_calls += 1;
            self.inner
                .prepare_runtime_and_build_apps(request, packages, working)
        }
        fn prepare_speech_models(
            &mut self,
            request: &Request,
            model: &str,
            working: &Path,
        ) -> crate::Result<Value> {
            self.inner.prepare_speech_models(request, model, working)
        }
        fn build_chat_apps(
            &mut self,
            request: &Request,
            packages: &[&str],
            working: &Path,
        ) -> crate::Result<Value> {
            self.inner.build_chat_apps(request, packages, working)
        }
        fn build_speech_services(
            &mut self,
            request: &Request,
            model: &str,
            working: &Path,
        ) -> crate::Result<Value> {
            self.inner.build_speech_services(request, model, working)
        }
        fn create_frontend_key(&mut self, parent: &Path) -> crate::Result<PathBuf> {
            self.inner.create_frontend_key(parent)
        }
        fn launch(
            &mut self,
            executable: &Path,
            arguments: &[OsString],
            working: &Path,
            environment: &BTreeMap<String, String>,
        ) -> crate::Result<u32> {
            <Recorder as LaunchOperations>::launch(
                &mut self.inner,
                executable,
                arguments,
                working,
                environment,
            )
        }
    }

    let mut prebuilt = fixture("staged-model-prebuilt")?;
    prebuilt.request["NativeEngine"] = json!(true);
    prebuilt.request["PreparationStage"] = json!("model");
    let mut spy = StageSpy {
        inner: Recorder::new(prebuilt.root.clone()),
        runtime_and_build_calls: 0,
        inference_and_artifacts_calls: Vec::new(),
    };
    prepare_backend(plan(prebuilt.request)?, &mut spy, &prebuilt.working)?;
    assert_eq!(spy.runtime_and_build_calls, 0);
    assert_eq!(spy.inference_and_artifacts_calls, vec![(true, true)]);
    fs::remove_dir_all(prebuilt.root).map_err(|error| error.to_string())
}

#[test]
fn best_defaults_wire_rsq4kvf_checkpoints_hexagon_poll_and_v0_1_50_coexistence() -> crate::Result<()>
{
    let fixture = fixture("best-defaults")?;
    let gib = 1024_u64 * 1024 * 1024;
    let ample = bonsai_cpu_policy::Bonsai25MemorySnapshot {
        total_physical_bytes: 32 * gib,
        available_physical_bytes: 32 * gib,
    };

    // 1. Pinned v0.1.49 baseline defaults: Rsq4Kvf, PromptEndAndLatest (2 checkpoints),
    //    hexagon_poll_ms = 2, tile=16, wy-f32, without auto suffix.
    let mut base: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    base.native_engine = true;
    base.validate_native_runtime_with_capabilities(None, Some(ample), true, false, false)?;
    assert_eq!(base.kv_cache, Some(KvCache::Rsq4Kvf));
    assert_eq!(base.prompt_reuse, Some(PromptReuse::PromptEndAndLatest));
    assert_eq!(base.prompt_reuse_checkpoints, Some(2));
    assert_eq!(base.hexagon_poll_ms, Some(2));
    assert_eq!(base.cpu_prefill_tokens, Some(16));
    assert_eq!(base.cpu_prefill_gdn, Some(CpuPrefillGdn::WyF32));
    assert_eq!(base.spec_type, None);
    assert_eq!(base.draft_max, None);

    // Non-NariQ Cpu/Vulkan/NariQ suppress hexagon_poll_ms default.
    let mut cpu_req: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    cpu_req.native_engine = true;
    cpu_req.placement = Some(Placement::Cpu);
    cpu_req.validate_native_runtime_with_capabilities(None, Some(ample), true, false, false)?;
    assert_eq!(cpu_req.hexagon_poll_ms, None);

    let mut nariq_req: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    nariq_req.native_engine = true;
    nariq_req.nariq_variant = Some(bonsai_cpu_policy::NariqVariant::Bpw2_5);
    nariq_req.validate_native_runtime_with_capabilities(None, Some(ample), true, false, false)?;
    assert_eq!(nariq_req.hexagon_poll_ms, None);
    assert_eq!(nariq_req.kv_cache, Some(KvCache::Rsq4Kvf));

    // 2. Prompt-reuse checkpoint fallback from 2 -> 1 when calibrated CoW memory admits 1 but not 2.
    let mut tight_probe: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    tight_probe.native_engine = true;
    tight_probe.bonsai25_variant = Some(bonsai_cpu_policy::Bonsai25Variant::Ptq1);
    tight_probe.kv_cache = Some(KvCache::Rsq4Kvf);
    tight_probe.prompt_reuse = Some(PromptReuse::PromptEndAndLatest);
    tight_probe.cpu_prefill_tokens = Some(16);
    tight_probe.cpu_prefill_gdn = Some(CpuPrefillGdn::WyF32);
    tight_probe.prompt_reuse_checkpoints = Some(1);
    let (profile, mut opts1) =
        tight_probe.calibrated_pq2_profile_and_options_with_coexistence(false);
    opts1.weight_packing = bonsai_cpu_policy::context::BonsaiWeightPacking::Bonsai25Ptq1;
    let plan1 = bonsai_cpu_policy::context::BonsaiContextPlan::for_calibrated_execution(
        32 * gib,
        profile,
        opts1,
    )
    .map_err(|e| e.to_string())?;
    // Find exact minimum RAM for 1 checkpoint and ensure 2 checkpoints needs strictly more.
    let mut lo = 4 * gib;
    let mut hi = 32 * gib;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if bonsai_cpu_policy::context::BonsaiContextPlan::for_calibrated_execution(
            mid, profile, opts1,
        )
        .is_ok()
        {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let _ = plan1;
    let tight_mem = bonsai_cpu_policy::Bonsai25MemorySnapshot {
        total_physical_bytes: 16 * gib,
        available_physical_bytes: lo,
    };
    let mut fallback_req: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    fallback_req.native_engine = true;
    fallback_req.bonsai25_variant = Some(bonsai_cpu_policy::Bonsai25Variant::Ptq1);
    fallback_req.validate_native_runtime_with_capabilities(
        None,
        Some(tight_mem),
        true,
        false,
        false,
    )?;
    assert_eq!(fallback_req.prompt_reuse_checkpoints, Some(1));

    // 3. v0.1.50 coexistence auto-activates suffix (draft_max=4) alongside wy-f32 + mmproj,
    //    and forwards ExtraLoras + CompactedFfnPlan + FfnCompensation.
    let mut v50: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    v50.native_engine = true;
    v50.extra_loras = vec![fixture.root.join("extra-1.gguf")];
    v50.compacted_ffn_plan = Some(fixture.root.join("plan.json"));
    v50.ffn_compensation = Some(fixture.root.join("comp.json"));
    let mut v50_rejected: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    v50_rejected.native_engine = true;
    v50_rejected.extra_loras = v50.extra_loras.clone();
    v50_rejected.compacted_ffn_plan = v50.compacted_ffn_plan.clone();
    v50_rejected.ffn_compensation = v50.ffn_compensation.clone();
    assert!(
        v50_rejected
            .validate_native_runtime_with_capabilities(None, Some(ample), true, false, false)
            .is_err()
    );
    let mut ambiguous: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    ambiguous.native_engine = true;
    ambiguous.extra_loras = v50.extra_loras.clone();
    assert!(
        ambiguous
            .validate_native_runtime_with_capabilities(None, Some(ample), true, true, false)
            .is_err()
    );
    v50.no_daisyrose_lora = true;
    v50.validate_native_runtime_with_capabilities(None, Some(ample), true, true, false)?;
    assert_eq!(v50.spec_type, Some(SpeculationType::Suffix));
    assert_eq!(v50.draft_max, Some(4));
    assert_eq!(v50.cpu_prefill_tokens, Some(16));
    assert_eq!(v50.cpu_prefill_gdn, Some(CpuPrefillGdn::WyF32));
    assert!(!v50.no_mmproj);
    assert!(v50.requests_vision_with_coexistence(true));

    let prepared = prepared_configuration(&v50, None, false, false, &fixture.working)?;
    assert_eq!(prepared.configuration_v1.extra_loras, v50.extra_loras);
    assert_eq!(
        prepared.configuration_v1.compacted_ffn_plan,
        v50.compacted_ffn_plan
    );
    assert_eq!(
        prepared.configuration_v1.ffn_compensation,
        v50.ffn_compensation
    );
    let args = legacy_arguments(&prepared.configuration_v1)?;
    assert!(args.iter().any(|arg| arg == "--no-daisyrose-lora"));
    assert!(args.windows(2).any(|w| w[0] == "--extra-lora"));
    assert!(args.windows(2).any(|w| w[0] == "--compacted-ffn-plan"));
    assert!(args.windows(2).any(|w| w[0] == "--ffn-compensation"));
    assert!(args.windows(2).any(|w| w == ["--kv-cache", "rsq4kvf"]));
    assert!(args.windows(2).any(|w| w == ["--hexagon-poll-ms", "2"]));
    assert!(args.windows(2).any(|w| w == ["--spec-type", "suffix"]));
    assert!(args.windows(2).any(|w| w == ["--draft-max", "4"]));

    fs::remove_dir_all(fixture.root).map_err(|error| error.to_string())
}

#[test]
fn vision_projector_validates_v0_1_55_gate_conflicts_and_prepared_serialization()
-> crate::Result<()> {
    let fixture = fixture("vision-projector")?;
    let gib = 1024_u64 * 1024 * 1024;
    let ample = bonsai_cpu_policy::Bonsai25MemorySnapshot {
        total_physical_bytes: 32 * gib,
        available_physical_bytes: 32 * gib,
    };

    // 1. Explicit Zwz2 requires prism-inference >= 0.1.55.
    let mut zwz2_payload = fixture.request.clone();
    zwz2_payload["VisionProjector"] = json!("zwz2");
    let mut zwz2_rejected: Request =
        serde_json::from_value(zwz2_payload.clone()).map_err(|e| e.to_string())?;
    let err = zwz2_rejected
        .validate_native_runtime_with_capabilities(None, Some(ample), true, true, false)
        .err()
        .ok_or("Expected zwz2 to be rejected when v0.1.55 is unsupported.")?;
    assert!(err.contains("0.1.55"), "{err}");
    assert!(
        prepare_for_host_with_capabilities(
            serde_json::from_value(zwz2_payload.clone()).map_err(|e| e.to_string())?,
            true,
            None,
            Some(ample),
            true,
            true,
            false,
        )
        .is_err()
    );

    let zwz2_plan = prepare_for_host_with_capabilities(
        serde_json::from_value(zwz2_payload).map_err(|e| e.to_string())?,
        true,
        None,
        Some(ample),
        true,
        true,
        true,
    )?;
    assert_eq!(
        zwz2_plan.request.vision_projector,
        Some(VisionProjector::Zwz2)
    );
    assert_eq!(
        zwz2_plan.request.resolved_vision_projector_with(true)?,
        VisionProjector::Zwz2
    );
    let zwz2_prepared =
        prepared_configuration(&zwz2_plan.request, None, false, false, &fixture.working)?;
    assert_eq!(
        zwz2_prepared.configuration_v1.vision_projector,
        Some(VisionProjector::Zwz2)
    );
    let zwz2_json = serde_json::to_value(&zwz2_prepared).map_err(|e| e.to_string())?;
    assert_eq!(zwz2_json["ConfigurationV1"]["VisionProjector"], "zwz2");
    let zwz2_roundtrip: PreparedResponse =
        serde_json::from_value(zwz2_json).map_err(|e| e.to_string())?;
    assert_eq!(
        zwz2_roundtrip.configuration_v1.vision_projector,
        Some(VisionProjector::Zwz2)
    );
    let zwz2_args = legacy_arguments(&zwz2_prepared.configuration_v1)?;
    assert!(
        zwz2_args
            .windows(2)
            .any(|w| w == ["--vision-projector", "zwz2"])
    );
    assert!(!zwz2_args.iter().any(|arg| arg == "--no-mmproj"));

    // 2. Explicit Bonsai is admitted regardless of v0.1.55 capability and serializes cleanly.
    let mut bonsai_payload = fixture.request.clone();
    bonsai_payload["VisionProjector"] = json!("bonsai");
    let bonsai_plan = prepare_for_host_with_capabilities(
        serde_json::from_value(bonsai_payload).map_err(|e| e.to_string())?,
        true,
        None,
        Some(ample),
        true,
        true,
        false,
    )?;
    assert_eq!(
        bonsai_plan.request.resolved_vision_projector_with(false)?,
        VisionProjector::Bonsai
    );
    let bonsai_prepared =
        prepared_configuration(&bonsai_plan.request, None, false, false, &fixture.working)?;
    assert_eq!(
        bonsai_prepared.configuration_v1.vision_projector,
        Some(VisionProjector::Bonsai)
    );
    let bonsai_json = serde_json::to_value(&bonsai_prepared).map_err(|e| e.to_string())?;
    assert_eq!(bonsai_json["ConfigurationV1"]["VisionProjector"], "bonsai");
    let bonsai_args = legacy_arguments(&bonsai_prepared.configuration_v1)?;
    assert!(
        bonsai_args
            .windows(2)
            .any(|w| w == ["--vision-projector", "bonsai"])
    );

    // 3. Omitted VisionProjector follows effective_default_vision_projector and omits CLI override.
    let default_req: Request =
        serde_json::from_value(fixture.request.clone()).map_err(|e| e.to_string())?;
    assert_eq!(default_req.vision_projector, None);
    assert_eq!(
        default_req.resolved_vision_projector_with(false)?,
        effective_default_vision_projector(false)?
    );
    assert_eq!(
        default_req.resolved_vision_projector_with(true)?,
        effective_default_vision_projector(true)?
    );
    let default_prepared =
        prepared_configuration(&default_req, None, false, false, &fixture.working)?;
    assert_eq!(default_prepared.configuration_v1.vision_projector, None);
    let default_json = serde_json::to_value(&default_prepared).map_err(|e| e.to_string())?;
    let default_roundtrip: PreparedResponse =
        serde_json::from_value(default_json).map_err(|e| e.to_string())?;
    assert_eq!(default_roundtrip.configuration_v1.vision_projector, None);
    let default_args = legacy_arguments(&default_prepared.configuration_v1)?;
    assert!(!default_args.iter().any(|arg| arg == "--vision-projector"));

    // 4. Reject invalid VisionProjector values and conflicts with NoMmproj, NariqVariant, and Vulkan.
    let mut bad_value = fixture.request.clone();
    bad_value["VisionProjector"] = json!("unknown");
    assert!(serde_json::from_value::<Request>(bad_value).is_err());

    for patch in [
        json!({"NoMmproj": true, "VisionProjector": "zwz2"}),
        json!({"NoMmproj": true, "VisionProjector": "bonsai"}),
        json!({"NariqVariant": "2.5bpw", "VisionProjector": "bonsai"}),
        json!({"Placement": "vulkan", "VisionProjector": "bonsai"}),
    ] {
        let mut conflict = fixture.request.clone();
        if let (Some(target), Some(patch_obj)) = (conflict.as_object_mut(), patch.as_object()) {
            for (key, value) in patch_obj {
                target.insert(key.clone(), value.clone());
            }
        }
        let mut req: Request = serde_json::from_value(conflict).map_err(|e| e.to_string())?;
        assert!(
            req.validate_native_runtime_with_capabilities(None, Some(ample), true, true, true)
                .is_err(),
            "expected conflict rejection for {patch}"
        );
        assert!(
            req.resolved_vision_projector_with(true).is_err(),
            "expected resolved_vision_projector_with rejection for {patch}"
        );
    }

    // 5. When VisionProjector is None, non-vision modes resolve to Bonsai without failing.
    for patch in [
        json!({"NoMmproj": true}),
        json!({"NariqVariant": "2.5bpw"}),
        json!({"Placement": "vulkan"}),
    ] {
        let mut non_vision = fixture.request.clone();
        if let (Some(target), Some(patch_obj)) = (non_vision.as_object_mut(), patch.as_object()) {
            for (key, value) in patch_obj {
                target.insert(key.clone(), value.clone());
            }
        }
        let req: Request = serde_json::from_value(non_vision).map_err(|e| e.to_string())?;
        assert_eq!(
            req.resolved_vision_projector_with(true)?,
            VisionProjector::Bonsai
        );
    }

    fs::remove_dir_all(fixture.root).map_err(|error| error.to_string())
}
