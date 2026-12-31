//! GPU ClearType dual-source blending pipeline, shelf-packed RGBA8 glyph atlas,
//! and batched `egui_wgpu::CallbackTrait` rendering.

use super::dwrite::{
    DirectWriteEngine, GlyphCacheKey, MonitorCalibration, PixelGeometry, SubpixelBin,
};
use eframe::{
    egui::{self, Color32},
    egui_wgpu,
};
use std::{
    borrow::Cow,
    collections::HashMap,
    num::NonZeroU64,
    ops::Range,
    sync::{Arc, Mutex},
};

const ATLAS_WIDTH: u32 = 2_048;
const INITIAL_ATLAS_HEIGHT: u32 = 512;
const MAX_ATLAS_HEIGHT: u32 = 4_096;
const ATLAS_PADDING: u32 = 1;
const MAX_DIRTY_RECTS: usize = 16;
const INITIAL_VERTEX_CAPACITY: usize = 4_096;
const INITIAL_INDEX_CAPACITY: usize = 6_144;

#[derive(Clone, Copy, Debug, PartialEq)]
struct ClearTypeUniforms {
    screen_size_px: [f32; 2],
    inv_atlas_size: [f32; 2],
    inv_gamma: f32,
    enhanced_contrast: f32,
    clear_type_level: f32,
    is_srgb_target: u32,
    is_high_contrast: u32,
}

impl ClearTypeUniforms {
    const BYTE_SIZE: usize = 48;

    fn to_le_bytes(self) -> [u8; Self::BYTE_SIZE] {
        let mut out = [0_u8; Self::BYTE_SIZE];
        out[0..4].copy_from_slice(&self.screen_size_px[0].to_le_bytes());
        out[4..8].copy_from_slice(&self.screen_size_px[1].to_le_bytes());
        out[8..12].copy_from_slice(&self.inv_atlas_size[0].to_le_bytes());
        out[12..16].copy_from_slice(&self.inv_atlas_size[1].to_le_bytes());
        out[16..20].copy_from_slice(&self.inv_gamma.to_le_bytes());
        out[20..24].copy_from_slice(&self.enhanced_contrast.to_le_bytes());
        out[24..28].copy_from_slice(&self.clear_type_level.to_le_bytes());
        out[28..32].copy_from_slice(&self.is_srgb_target.to_le_bytes());
        out[32..36].copy_from_slice(&self.is_high_contrast.to_le_bytes());
        out
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Direct single-pass quad vertex packing avoids intermediate heap staging."
)]
fn pack_quad_vertices(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    u0: f32,
    v0: f32,
    u1: f32,
    v1: f32,
    color_u32: u32,
) -> [u8; 80] {
    let mut out = [0_u8; 80];
    let color = color_u32.to_le_bytes();
    let verts = [
        (x0, y0, u0, v0),
        (x1, y0, u1, v0),
        (x1, y1, u1, v1),
        (x0, y1, u0, v1),
    ];
    for (i, (px, py, u, v)) in verts.into_iter().enumerate() {
        let base = i * 20;
        out[base..base + 4].copy_from_slice(&px.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&py.to_le_bytes());
        out[base + 8..base + 12].copy_from_slice(&u.to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&v.to_le_bytes());
        out[base + 16..base + 20].copy_from_slice(&color);
    }
    out
}

fn pack_quad_indices(base: u32) -> [u8; 24] {
    let mut out = [0_u8; 24];
    let indices = [base, base + 1, base + 2, base, base + 2, base + 3];
    for (i, idx) in indices.into_iter().enumerate() {
        let offset = i * 4;
        out[offset..offset + 4].copy_from_slice(&idx.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct AtlasGlyphEntry {
    x_px: u32,
    y_px: u32,
    width: u32,
    height: u32,
    offset_x_px: i32,
    offset_y_px: i32,
}

pub(super) struct GlyphAtlas {
    width: u32,
    height: u32,
    max_height: u32,
    cursor_x: u32,
    cursor_y: u32,
    row_height: u32,
    pixels: Vec<u8>,
    entries: HashMap<GlyphCacheKey, Option<AtlasGlyphEntry>>,
    dirty_rects: Vec<[u32; 4]>,
    recreate_gpu_texture: bool,
}

impl GlyphAtlas {
    pub(super) fn new(max_texture_side: u32) -> Self {
        let width = ATLAS_WIDTH.min(max_texture_side).max(512);
        let max_height = MAX_ATLAS_HEIGHT
            .min(max_texture_side)
            .max(INITIAL_ATLAS_HEIGHT);
        let height = INITIAL_ATLAS_HEIGHT.min(max_height);
        let byte_len = usize::try_from(width)
            .unwrap_or(512)
            .saturating_mul(usize::try_from(height).unwrap_or(512))
            .saturating_mul(4);
        Self {
            width,
            height,
            max_height,
            cursor_x: 0,
            cursor_y: 0,
            row_height: 0,
            pixels: vec![0_u8; byte_len],
            entries: HashMap::new(),
            dirty_rects: Vec::new(),
            recreate_gpu_texture: true,
        }
    }

    fn fill_ratio(&self) -> f32 {
        let used_h = self.cursor_y.saturating_add(self.row_height);
        f32::from(u16::try_from(used_h).unwrap_or(u16::MAX))
            / f32::from(u16::try_from(self.max_height.max(1)).unwrap_or(u16::MAX))
    }

    fn clear(&mut self) {
        self.pixels.fill(0);
        self.cursor_x = 0;
        self.cursor_y = 0;
        self.row_height = 0;
        self.entries.clear();
        self.dirty_rects.clear();
        if !self.recreate_gpu_texture {
            self.dirty_rects.push([0, 0, self.width, self.height]);
        }
    }

    fn record_dirty_rect(&mut self, dst_x: u32, dst_y: u32, max_x: u32, max_y: u32) {
        if self.dirty_rects.first() == Some(&[0, 0, self.width, self.height]) {
            return;
        }
        if let Some([x0, y0, x1, y1]) = self.dirty_rects.last_mut()
            && *y0 == dst_y
            && dst_x >= *x1
            && dst_x <= x1.saturating_add(ATLAS_PADDING)
        {
            *x0 = (*x0).min(dst_x);
            *x1 = (*x1).max(max_x);
            *y1 = (*y1).max(max_y);
            return;
        }
        self.dirty_rects.push([dst_x, dst_y, max_x, max_y]);
        if self.dirty_rects.len() > MAX_DIRTY_RECTS {
            let mut min_y = u32::MAX;
            let mut max_y_band = 0_u32;
            for &[_, ry0, _, ry1] in &self.dirty_rects {
                min_y = min_y.min(ry0);
                max_y_band = max_y_band.max(ry1);
            }
            self.dirty_rects.clear();
            self.dirty_rects.push([0, min_y, self.width, max_y_band]);
        }
    }

    fn allocate_and_copy(
        &mut self,
        w: u32,
        h: u32,
        offset_x_px: i32,
        offset_y_px: i32,
        rgba8: &[u8],
    ) -> Option<AtlasGlyphEntry> {
        if w == 0 || h == 0 || w > self.width || h > self.max_height {
            return None;
        }
        if self.cursor_x + w > self.width {
            self.cursor_x = 0;
            self.cursor_y = self
                .cursor_y
                .saturating_add(self.row_height + ATLAS_PADDING);
            self.row_height = 0;
        }
        let next_row_height = self.row_height.max(h);
        let required_h = self.cursor_y.saturating_add(next_row_height);
        if required_h > self.max_height {
            return None;
        }
        if required_h > self.height {
            let mut new_h = self.height;
            while new_h < required_h && new_h < self.max_height {
                new_h = (new_h * 2).min(self.max_height);
            }
            let new_len = usize::try_from(self.width)
                .ok()?
                .checked_mul(usize::try_from(new_h).ok()?)?
                .checked_mul(4)?;
            self.pixels.resize(new_len, 0);
            self.height = new_h;
            self.recreate_gpu_texture = true;
        }

        let dst_x = self.cursor_x;
        let dst_y = self.cursor_y;
        self.row_height = next_row_height;
        self.cursor_x = self.cursor_x.saturating_add(w + ATLAS_PADDING);

        let atlas_w = usize::try_from(self.width).ok()?;
        let gw = usize::try_from(w).ok()?;
        let gh = usize::try_from(h).ok()?;
        let dx = usize::try_from(dst_x).ok()?;
        let dy = usize::try_from(dst_y).ok()?;
        for row in 0..gh {
            let src_start = row * gw * 4;
            let dst_start = ((dy + row) * atlas_w + dx) * 4;
            let row_bytes = gw * 4;
            self.pixels[dst_start..dst_start + row_bytes]
                .copy_from_slice(&rgba8[src_start..src_start + row_bytes]);
        }

        if !self.recreate_gpu_texture {
            self.record_dirty_rect(dst_x, dst_y, dst_x + w, dst_y + h);
        }

        Some(AtlasGlyphEntry {
            x_px: dst_x,
            y_px: dst_y,
            width: w,
            height: h,
            offset_x_px,
            offset_y_px,
        })
    }

    fn get_cached(&self, key: GlyphCacheKey) -> Option<Option<AtlasGlyphEntry>> {
        self.entries.get(&key).copied()
    }

    fn rasterize_and_insert(
        &mut self,
        engine: &mut DirectWriteEngine,
        key: GlyphCacheKey,
    ) -> Option<AtlasGlyphEntry> {
        let entry = engine.rasterize_glyph(key).and_then(|bmp| {
            self.allocate_and_copy(
                bmp.width,
                bmp.height,
                bmp.offset_x_px,
                bmp.offset_y_px,
                bmp.rgba8,
            )
        });
        self.entries.insert(key, entry);
        entry
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GlyphDrawRequest {
    pub(super) face_id: u32,
    pub(super) glyph_id: u16,
    pub(super) em_size_q8: u16,
    pub(super) bin: SubpixelBin,
    pub(super) x_int_px: i32,
    pub(super) y_int_px: i32,
    pub(super) color: Color32,
}

#[derive(Clone)]
pub(super) struct DirectWritePaintCallback {
    pub(super) frame_id: u64,
    pub(super) batch_id: u32,
    pub(super) is_high_contrast: bool,
    pub(super) glyphs: Arc<[GlyphDrawRequest]>,
}

pub(super) struct DirectWriteGpuResources {
    engine: Arc<Mutex<DirectWriteEngine>>,
    hwnd: Option<isize>,
    target_format: wgpu::TextureFormat,
    supports_dual_source: bool,
    atlas: GlyphAtlas,
    atlas_texture: wgpu::Texture,
    atlas_bind_group: wgpu::BindGroup,
    atlas_bind_group_layout: wgpu::BindGroupLayout,
    atlas_sampler: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    dual_src_pipeline: Option<wgpu::RenderPipeline>,
    grayscale_pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity_bytes: u64,
    index_buffer: wgpu::Buffer,
    index_capacity_bytes: u64,
    screen_size_px: [u32; 2],
    active_frame_id: Option<u64>,
    uploaded_frame_id: Option<u64>,
    active_calibration: MonitorCalibration,
    active_uses_cleartype: bool,
    is_high_contrast: bool,
    vertex_upload_bytes: Vec<u8>,
    index_upload_bytes: Vec<u8>,
    atlas_patch_bytes: Vec<u8>,
    batch_ranges: HashMap<u32, Range<u32>>,
}

impl DirectWriteGpuResources {
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        msaa_samples: u32,
        depth_stencil_format: Option<wgpu::TextureFormat>,
        engine: Arc<Mutex<DirectWriteEngine>>,
        hwnd: Option<isize>,
    ) -> Self {
        let supports_dual_source = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        let active_calibration = engine.lock().map(|e| e.calibration()).unwrap_or_default();
        let max_tex_dim = device.limits().max_texture_dimension_2d;
        let mut atlas = GlyphAtlas::new(max_tex_dim);
        atlas.recreate_gpu_texture = false;

        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("dwrite_atlas_sampler_nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let uniform_size = u64::try_from(ClearTypeUniforms::BYTE_SIZE).unwrap_or(48);
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dwrite_uniform_buffer"),
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("dwrite_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(uniform_size),
                    },
                    count: None,
                }],
            });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dwrite_uniform_bg"),
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let atlas_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("dwrite_atlas_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let (atlas_texture, atlas_bind_group) = create_atlas_gpu_texture(
            device,
            queue,
            &atlas_bind_group_layout,
            &atlas_sampler,
            atlas.width,
            atlas.height,
            &atlas.pixels,
        );

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dwrite_pipeline_layout"),
            bind_group_layouts: &[
                Some(&uniform_bind_group_layout),
                Some(&atlas_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let dual_src_pipeline = supports_dual_source.then(|| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("dwrite_cleartype_dual_src"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(concat!(
                    "enable dual_source_blending;\n",
                    include_str!("cleartype_common.wgsl"),
                    include_str!("cleartype_dual_src.wgsl"),
                ))),
            });
            let blend = wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc1,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc1Alpha,
                    operation: wgpu::BlendOperation::Add,
                },
            };
            build_pipeline(
                device,
                &pipeline_layout,
                &shader,
                target_format,
                blend,
                msaa_samples,
                depth_stencil_format,
                "dwrite_dual_src_pipeline",
            )
        });

        let grayscale_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dwrite_cleartype_grayscale"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(concat!(
                include_str!("cleartype_common.wgsl"),
                include_str!("cleartype_grayscale.wgsl"),
            ))),
        });
        let grayscale_pipeline = build_pipeline(
            device,
            &pipeline_layout,
            &grayscale_shader,
            target_format,
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            msaa_samples,
            depth_stencil_format,
            "dwrite_grayscale_pipeline",
        );

        let vertex_capacity_bytes = u64::try_from(INITIAL_VERTEX_CAPACITY * 20).unwrap_or(81_920);
        let index_capacity_bytes = u64::try_from(INITIAL_INDEX_CAPACITY * 4).unwrap_or(24_576);
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dwrite_vertex_buffer"),
            size: vertex_capacity_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dwrite_index_buffer"),
            size: index_capacity_bytes,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            engine,
            hwnd,
            target_format,
            supports_dual_source,
            atlas,
            atlas_texture,
            atlas_bind_group,
            atlas_bind_group_layout,
            atlas_sampler,
            uniform_buffer,
            uniform_bind_group,
            dual_src_pipeline,
            grayscale_pipeline,
            vertex_buffer,
            vertex_capacity_bytes,
            index_buffer,
            index_capacity_bytes,
            screen_size_px: [1, 1],
            active_frame_id: None,
            uploaded_frame_id: None,
            active_calibration,
            active_uses_cleartype: false,
            is_high_contrast: false,
            vertex_upload_bytes: Vec::with_capacity(INITIAL_VERTEX_CAPACITY * 20),
            index_upload_bytes: Vec::with_capacity(INITIAL_INDEX_CAPACITY * 4),
            atlas_patch_bytes: Vec::new(),
            batch_ranges: HashMap::new(),
        }
    }

    pub(super) fn engine(&self) -> &Arc<Mutex<DirectWriteEngine>> {
        &self.engine
    }

    fn uses_cleartype(&self, pixel_geometry: PixelGeometry) -> bool {
        self.supports_dual_source
            && self.dual_src_pipeline.is_some()
            && !self.is_high_contrast
            && pixel_geometry != PixelGeometry::Flat
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Pipeline creation binds explicit target format, blend state, and MSAA settings."
)]
fn build_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    blend: wgpu::BlendState,
    msaa_samples: u32,
    depth_stencil_format: Option<wgpu::TextureFormat>,
    label: &str,
) -> wgpu::RenderPipeline {
    let depth_stencil = depth_stencil_format.map(|format| wgpu::DepthStencilState {
        format,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::Always),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 20,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Uint32],
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil,
        multisample: wgpu::MultisampleState {
            count: msaa_samples.max(1),
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_atlas_gpu_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
    pixels: &[u8],
) -> (wgpu::Texture, wgpu::BindGroup) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dwrite_glyph_atlas"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dwrite_atlas_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    (texture, bind_group)
}

impl egui_wgpu::CallbackTrait for DirectWritePaintCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<DirectWriteGpuResources>() else {
            return Vec::new();
        };

        res.screen_size_px = screen_descriptor.size_in_pixels;

        if res.active_frame_id != Some(self.frame_id) {
            res.active_frame_id = Some(self.frame_id);
            res.vertex_upload_bytes.clear();
            res.index_upload_bytes.clear();
            res.batch_ranges.clear();
            res.is_high_contrast = self.is_high_contrast;
            let Ok(mut engine) = res.engine.lock() else {
                return Vec::new();
            };
            let prev_geom = engine.calibration().pixel_geometry;
            if engine.refresh_calibration(res.hwnd, false)
                && engine.calibration().pixel_geometry != prev_geom
            {
                res.atlas.clear();
            } else if res.atlas.fill_ratio() > 0.85 {
                res.atlas.clear();
            }
            let cal = engine.calibration();
            res.active_calibration = cal;
            res.active_uses_cleartype = res.uses_cleartype(cal.pixel_geometry);
        }

        let clear_type = res.active_uses_cleartype;
        res.vertex_upload_bytes
            .reserve(self.glyphs.len().saturating_mul(80));
        res.index_upload_bytes
            .reserve(self.glyphs.len().saturating_mul(24));

        let start_index = u32::try_from(res.index_upload_bytes.len() / 4).unwrap_or(u32::MAX);
        let mut engine_guard = None;
        for req in self.glyphs.iter() {
            let key = GlyphCacheKey {
                face_id: req.face_id,
                glyph_id: req.glyph_id,
                em_size_q8: req.em_size_q8,
                bin: req.bin,
                clear_type,
            };
            let entry = if let Some(cached) = res.atlas.get_cached(key) {
                cached
            } else {
                // Reuse the locked engine on subsequent misses, or acquire and
                // store the guard on the first miss.
                let engine = if let Some(engine) = engine_guard.as_deref_mut() {
                    engine
                } else {
                    let Ok(guard) = res.engine.lock() else {
                        break;
                    };
                    &mut **engine_guard.insert(guard)
                };
                res.atlas.rasterize_and_insert(engine, key)
            };
            let Some(entry) = entry else {
                continue;
            };
            let x0 = i32_to_f32(req.x_int_px.saturating_add(entry.offset_x_px));
            let y0 = i32_to_f32(req.y_int_px.saturating_add(entry.offset_y_px));
            let x1 = x0 + u32_to_f32(entry.width);
            let y1 = y0 + u32_to_f32(entry.height);

            let u0 = u32_to_f32(entry.x_px);
            let v0 = u32_to_f32(entry.y_px);
            let u1 = u32_to_f32(entry.x_px + entry.width);
            let v1 = u32_to_f32(entry.y_px + entry.height);
            let color_u32 = u32::from_le_bytes(req.color.to_array());

            let Ok(base) = u32::try_from(res.vertex_upload_bytes.len() / 20) else {
                break;
            };
            if base > u32::MAX - 4 {
                break;
            }
            res.vertex_upload_bytes
                .extend_from_slice(&pack_quad_vertices(
                    x0, y0, x1, y1, u0, v0, u1, v1, color_u32,
                ));
            res.index_upload_bytes
                .extend_from_slice(&pack_quad_indices(base));
        }
        let end_index = u32::try_from(res.index_upload_bytes.len() / 4).unwrap_or(u32::MAX);
        res.batch_ranges
            .insert(self.batch_id, start_index..end_index);
        Vec::new()
    }

    fn finish_prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<DirectWriteGpuResources>() else {
            return Vec::new();
        };
        if res.uploaded_frame_id == Some(self.frame_id) {
            return Vec::new();
        }
        res.uploaded_frame_id = Some(self.frame_id);

        if res.atlas.recreate_gpu_texture {
            res.atlas.recreate_gpu_texture = false;
            res.atlas.dirty_rects.clear();
            let (tex, bg) = create_atlas_gpu_texture(
                device,
                queue,
                &res.atlas_bind_group_layout,
                &res.atlas_sampler,
                res.atlas.width,
                res.atlas.height,
                &res.atlas.pixels,
            );
            res.atlas_texture = tex;
            res.atlas_bind_group = bg;
        } else if !res.atlas.dirty_rects.is_empty() {
            let atlas_w = usize::try_from(res.atlas.width).unwrap_or(1);
            for [x0, y0, x1, y1] in res.atlas.dirty_rects.drain(..) {
                let w = x1.saturating_sub(x0);
                let h = y1.saturating_sub(y0);
                if w == 0 || h == 0 {
                    continue;
                }
                let x0_u = usize::try_from(x0).unwrap_or(0);
                let y0_u = usize::try_from(y0).unwrap_or(0);
                let w_u = usize::try_from(w).unwrap_or(0);
                let h_u = usize::try_from(h).unwrap_or(0);
                let patch_slice: &[u8] = if x0 == 0 && w == res.atlas.width {
                    let start = y0_u.saturating_mul(atlas_w).saturating_mul(4);
                    let end = (y0_u + h_u).saturating_mul(atlas_w).saturating_mul(4);
                    &res.atlas.pixels[start..end]
                } else {
                    res.atlas_patch_bytes.clear();
                    res.atlas_patch_bytes
                        .reserve(w_u.saturating_mul(h_u).saturating_mul(4));
                    for row in y0_u..y0_u + h_u {
                        let start = (row * atlas_w + x0_u) * 4;
                        res.atlas_patch_bytes
                            .extend_from_slice(&res.atlas.pixels[start..start + w_u * 4]);
                    }
                    &res.atlas_patch_bytes
                };
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &res.atlas_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: x0, y: y0, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    patch_slice,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }

        if res.index_upload_bytes.is_empty() {
            return Vec::new();
        }

        let cal = res.active_calibration;
        let screen_w = u32_to_f32(res.screen_size_px[0].max(1));
        let screen_h = u32_to_f32(res.screen_size_px[1].max(1));
        let inv_w = 1.0 / u32_to_f32(res.atlas.width.max(1));
        let inv_h = 1.0 / u32_to_f32(res.atlas.height.max(1));
        let uniform_bytes = ClearTypeUniforms {
            screen_size_px: [screen_w, screen_h],
            inv_atlas_size: [inv_w, inv_h],
            inv_gamma: 1.0 / cal.gamma,
            enhanced_contrast: cal.enhanced_contrast,
            clear_type_level: cal.clear_type_level,
            is_srgb_target: u32::from(res.target_format.is_srgb()),
            is_high_contrast: u32::from(res.is_high_contrast),
        }
        .to_le_bytes();
        queue.write_buffer(&res.uniform_buffer, 0, &uniform_bytes);

        let needed_v_bytes = u64::try_from(res.vertex_upload_bytes.len()).unwrap_or(0);
        if needed_v_bytes > res.vertex_capacity_bytes {
            let new_cap = needed_v_bytes
                .next_power_of_two()
                .max(res.vertex_capacity_bytes * 2);
            res.vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dwrite_vertex_buffer"),
                size: new_cap,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            res.vertex_capacity_bytes = new_cap;
        }
        queue.write_buffer(&res.vertex_buffer, 0, &res.vertex_upload_bytes);

        let needed_i_bytes = u64::try_from(res.index_upload_bytes.len()).unwrap_or(0);
        if needed_i_bytes > res.index_capacity_bytes {
            let new_cap = needed_i_bytes
                .next_power_of_two()
                .max(res.index_capacity_bytes * 2);
            res.index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dwrite_index_buffer"),
                size: new_cap,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            res.index_capacity_bytes = new_cap;
        }
        queue.write_buffer(&res.index_buffer, 0, &res.index_upload_bytes);

        Vec::new()
    }

    fn paint(
        &self,
        info: egui::epaint::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<DirectWriteGpuResources>() else {
            return;
        };
        let Some(range) = res.batch_ranges.get(&self.batch_id) else {
            return;
        };
        if range.is_empty() {
            return;
        }

        let screen_w = u32_to_f32(info.screen_size_px[0].max(1));
        let screen_h = u32_to_f32(info.screen_size_px[1].max(1));
        render_pass.set_viewport(0.0, 0.0, screen_w, screen_h, 0.0, 1.0);
        let pipeline = if res.active_uses_cleartype {
            res.dual_src_pipeline
                .as_ref()
                .unwrap_or(&res.grayscale_pipeline)
        } else {
            &res.grayscale_pipeline
        };
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, &res.uniform_bind_group, &[]);
        render_pass.set_bind_group(1, &res.atlas_bind_group, &[]);
        render_pass.set_vertex_buffer(0, res.vertex_buffer.slice(..));
        render_pass.set_index_buffer(res.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        render_pass.draw_indexed(range.clone(), 0, 0..1);
    }
}

fn u32_to_f32(value: u32) -> f32 {
    if let Ok(small) = u16::try_from(value) {
        return f32::from(small);
    }
    let hi = u16::try_from((value >> 16) & 0xFFFF).unwrap_or(0);
    let lo = u16::try_from(value & 0xFFFF).unwrap_or(0);
    f32::from(hi) * 65536.0 + f32::from(lo)
}

fn i32_to_f32(value: i32) -> f32 {
    if let Ok(small) = i16::try_from(value) {
        return f32::from(small);
    }
    if value >= 0 {
        u32_to_f32(value.cast_unsigned())
    } else {
        -u32_to_f32(value.unsigned_abs())
    }
}

#[cfg(test)]
fn cpu_cleartype_alpha_channel(
    cov: f32,
    fg_channel: f32,
    inv_gamma: f32,
    enhanced_contrast: f32,
    fg_luma: f32,
) -> f32 {
    let k = enhanced_contrast * (1.0 + (0.55 - 1.0) * fg_luma);
    let enhanced = cov * (k + 1.0) / (k * cov + 1.0);
    let a_dark = 1.0 - (1.0 - enhanced).max(0.0).powf(inv_gamma);
    let a_light = enhanced.max(0.0).powf(inv_gamma);
    a_dark + (a_light - a_dark) * fg_channel
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::directwrite::dwrite::{ClusterShape, FontSlot, quantize_q8};
    use eframe::egui::epaint::PaintCallbackInfo;
    use egui_wgpu::CallbackTrait as _;
    use std::task::{Context, Poll, Waker};

    fn block_on_ready<F: Future>(fut: F) -> Option<F::Output> {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut pinned = std::pin::pin!(fut);
        for _ in 0..10_000 {
            if let Poll::Ready(out) = pinned.as_mut().poll(&mut cx) {
                return Some(out);
            }
            std::thread::yield_now();
        }
        None
    }

    #[test]
    fn directwrite_gamma_and_enhanced_contrast_math_matches_expected_polarity() {
        let inv_gamma = 1.0 / 1.8;
        let dark_on_light = cpu_cleartype_alpha_channel(0.5, 0.05, inv_gamma, 0.5, 0.05);
        let light_on_dark = cpu_cleartype_alpha_channel(0.5, 0.95, inv_gamma, 0.5, 0.95);
        assert!(dark_on_light > 0.3 && dark_on_light < 0.7);
        assert!(light_on_dark > 0.55 && light_on_dark < 0.85);
        assert!(light_on_dark > dark_on_light);
    }

    #[test]
    fn gpu_cleartype_pipeline_renders_subpixel_text_to_offscreen_bgra8() {
        let Some(mut engine) = DirectWriteEngine::new(None) else {
            return;
        };
        let shaped = engine.shape_run(
            FontSlot::Proportional,
            "ClearType Typography",
            22.0,
            400.0,
            22.0,
            false,
        );
        let mut requests = Vec::new();
        let mut cursor_x = 16.0_f32;
        for cluster in shaped.clusters.iter() {
            if let ClusterShape::Glyphs {
                face_id,
                em_size_px,
                glyph_start,
                glyph_end,
            } = cluster.shape
            {
                let em_q8 = quantize_q8(em_size_px);
                for g in shaped.cluster_glyphs(glyph_start, glyph_end) {
                    let (x_int, bin) = SubpixelBin::from_pos(cursor_x + g.x_offset_px);
                    requests.push(GlyphDrawRequest {
                        face_id,
                        glyph_id: g.glyph_id,
                        em_size_q8: em_q8,
                        bin,
                        x_int_px: x_int,
                        y_int_px: 48,
                        color: Color32::from_rgb(30, 38, 32),
                    });
                    cursor_x += g.advance_px;
                }
            }
        }
        assert!(!requests.is_empty());

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let Some(Ok(adapter)) =
            block_on_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
        else {
            return;
        };
        let dual_src_supported = adapter
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        let required_features = if dual_src_supported {
            wgpu::Features::DUAL_SOURCE_BLENDING
        } else {
            wgpu::Features::empty()
        };
        let Some(Ok((device, queue))) =
            block_on_ready(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("dwrite_gpu_test_device"),
                required_features,
                ..Default::default()
            }))
        else {
            return;
        };

        let target_format = wgpu::TextureFormat::Bgra8Unorm;
        let engine_arc = Arc::new(Mutex::new(engine));
        let resources =
            DirectWriteGpuResources::new(&device, &queue, target_format, 1, None, engine_arc, None);
        assert_eq!(resources.supports_dual_source, dual_src_supported);

        let mut cb_resources = egui_wgpu::CallbackResources::default();
        cb_resources.insert(resources);

        let w = 320_u32;
        let h = 96_u32;
        let target_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dwrite_test_target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[target_format],
        });
        let view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [w, h],
            pixels_per_point: 1.0,
        };
        let callback = DirectWritePaintCallback {
            frame_id: 1,
            batch_id: 0,
            is_high_contrast: false,
            glyphs: Arc::from(requests),
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dwrite_test_encoder"),
        });
        let _ = callback.prepare(
            &device,
            &queue,
            &screen_desc,
            &mut encoder,
            &mut cb_resources,
        );
        let _ = callback.finish_prepare(&device, &queue, &mut encoder, &mut cb_resources);

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dwrite_test_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 250.0 / 255.0,
                            g: 248.0 / 255.0,
                            b: 242.0 / 255.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = pass.forget_lifetime();
            let info = PaintCallbackInfo {
                viewport: egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(u32_to_f32(w), u32_to_f32(h)),
                ),
                clip_rect: egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(u32_to_f32(w), u32_to_f32(h)),
                ),
                pixels_per_point: 1.0,
                screen_size_px: [w, h],
            };
            callback.paint(info, &mut pass, &cb_resources);
        }

        // wgpu requires bytes_per_row aligned to 256 (`320 * 4 = 1280`, already multiple of 256).
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dwrite_test_readback"),
            size: u64::from(w * h * 4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let mapped = Arc::new(Mutex::new(None));
        let mapped_cb = Arc::clone(&mapped);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            if let Ok(mut guard) = mapped_cb.lock() {
                *guard = Some(res.is_ok());
            }
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert_eq!(mapped.lock().ok().and_then(|g| *g), Some(true));

        let data_res = slice.get_mapped_range();
        assert!(data_res.is_ok());
        let Ok(data) = data_res else {
            return;
        };
        let bg = [242_u8, 248_u8, 250_u8]; // BGRA8 for #FAF8F2
        let mut ink_pixels = 0_usize;
        let mut subpixel_fringed_pixels = 0_usize;
        for px in data.chunks_exact(4) {
            if px[0] != bg[0] || px[1] != bg[1] || px[2] != bg[2] {
                ink_pixels += 1;
                // Check if R, G, B deltas relative to background differ (subpixel LCD anti-aliasing).
                let db = (i16::from(bg[0]) - i16::from(px[0])).abs();
                let dg = (i16::from(bg[1]) - i16::from(px[1])).abs();
                let dr = (i16::from(bg[2]) - i16::from(px[2])).abs();
                if (db - dg).abs() > 2 || (dg - dr).abs() > 2 {
                    subpixel_fringed_pixels += 1;
                }
            }
        }
        assert!(
            ink_pixels > 50,
            "Expected rendered glyph pixels, found {ink_pixels}"
        );
        if dual_src_supported {
            assert!(
                subpixel_fringed_pixels > 10,
                "Expected ClearType RGB subpixel coverage on dual-source adapter, found {subpixel_fringed_pixels}"
            );
        }
        drop(data);
        readback.unmap();
    }

    #[test]
    fn multi_rect_shelf_wrap_dirty_tracking_and_coalescing() {
        let mut atlas = GlyphAtlas::new(2048);
        atlas.recreate_gpu_texture = false;

        let glyph_rgba = vec![255_u8; 16 * 12 * 4];
        // Two allocations on the first shelf merge into one tight rect.
        let Some(e1) = atlas.allocate_and_copy(16, 10, 0, 0, &glyph_rgba) else {
            assert_eq!(atlas.width, 0, "first glyph allocation failed unexpectedly");
            return;
        };
        let Some(e2) = atlas.allocate_and_copy(12, 12, 0, 0, &glyph_rgba) else {
            assert_eq!(
                atlas.width, 0,
                "second glyph allocation failed unexpectedly"
            );
            return;
        };
        assert_eq!(e1.y_px, e2.y_px);
        assert_eq!(atlas.dirty_rects, vec![[0, 0, 16 + 1 + 12, 12]]);

        // Force a shelf wrap by allocating a wide glyph that does not fit in remaining width.
        let wide_w = atlas.width - 10;
        let wide_rgba = vec![128_u8; usize::try_from(wide_w * 8 * 4).unwrap_or(0)];
        let Some(e3) = atlas.allocate_and_copy(wide_w, 8, 0, 0, &wide_rgba) else {
            assert_eq!(
                atlas.width, 0,
                "wrapped glyph allocation failed unexpectedly"
            );
            return;
        };
        assert_eq!(e3.x_px, 0);
        assert_eq!(e3.y_px, 12 + ATLAS_PADDING);
        assert_eq!(atlas.dirty_rects, vec![[0, 0, 29, 12], [0, 13, wide_w, 21]]);

        // Wrap 15 more times so rect count exceeds MAX_DIRTY_RECTS (16) and coalesces to a y-band.
        for _ in 0..15 {
            let entry = atlas.allocate_and_copy(wide_w, 8, 0, 0, &wide_rgba);
            assert!(entry.is_some());
        }
        assert_eq!(atlas.dirty_rects.len(), 1);
        let band = atlas.dirty_rects[0];
        assert_eq!(band[0], 0);
        assert_eq!(band[1], 0);
        assert_eq!(band[2], atlas.width);
        assert!(band[3] >= 13 + 15 * 9);
    }

    #[test]
    fn single_pass_uniform_and_vertex_packing_layout() {
        let uniforms = ClearTypeUniforms {
            screen_size_px: [1280.0, 720.0],
            inv_atlas_size: [1.0 / 2048.0, 1.0 / 1024.0],
            inv_gamma: 1.0 / 1.8,
            enhanced_contrast: 0.5,
            clear_type_level: 1.0,
            is_srgb_target: 1,
            is_high_contrast: 0,
        };
        let bytes = uniforms.to_le_bytes();
        assert_eq!(bytes.len(), 48);
        assert_eq!(&bytes[0..4], &1280.0_f32.to_le_bytes());
        assert_eq!(&bytes[4..8], &720.0_f32.to_le_bytes());
        assert_eq!(&bytes[8..12], &(1.0_f32 / 2048.0).to_le_bytes());
        assert_eq!(&bytes[12..16], &(1.0_f32 / 1024.0).to_le_bytes());
        assert_eq!(&bytes[16..20], &(1.0_f32 / 1.8).to_le_bytes());
        assert_eq!(&bytes[20..24], &0.5_f32.to_le_bytes());
        assert_eq!(&bytes[24..28], &1.0_f32.to_le_bytes());
        assert_eq!(&bytes[28..32], &1_u32.to_le_bytes());
        assert_eq!(&bytes[32..36], &0_u32.to_le_bytes());
        assert_eq!(&bytes[36..48], &[0_u8; 12]);

        let verts = pack_quad_vertices(
            10.0,
            20.0,
            22.0,
            36.0,
            64.0,
            128.0,
            76.0,
            144.0,
            0x1122_3344,
        );
        assert_eq!(verts.len(), 80);
        // Vertex 0: (10, 20), uv (64, 128), color
        assert_eq!(&verts[0..4], &10.0_f32.to_le_bytes());
        assert_eq!(&verts[4..8], &20.0_f32.to_le_bytes());
        assert_eq!(&verts[8..12], &64.0_f32.to_le_bytes());
        assert_eq!(&verts[12..16], &128.0_f32.to_le_bytes());
        assert_eq!(&verts[16..20], &0x1122_3344_u32.to_le_bytes());
        // Vertex 2: (22, 36), uv (76, 144)
        assert_eq!(&verts[40..44], &22.0_f32.to_le_bytes());
        assert_eq!(&verts[44..48], &36.0_f32.to_le_bytes());
        assert_eq!(&verts[48..52], &76.0_f32.to_le_bytes());
        assert_eq!(&verts[52..56], &144.0_f32.to_le_bytes());

        let indices = pack_quad_indices(8);
        assert_eq!(indices.len(), 24);
        let decoded: Vec<u32> = indices
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(decoded, vec![8, 9, 10, 8, 10, 11]);
    }

    #[test]
    fn atlas_clear_retains_height_above_85_percent() {
        let mut atlas = GlyphAtlas::new(4096);
        atlas.recreate_gpu_texture = false;
        assert_eq!(atlas.height, INITIAL_ATLAS_HEIGHT);

        let row_h = 500_u32;
        let row_w = atlas.width;
        let rgba = vec![200_u8; usize::try_from(row_w * row_h * 4).unwrap_or(0)];
        // Fill past 85% of max_height (4096 * 0.85 = 3481.6) so atlas grows up to 4096.
        for _ in 0..7 {
            let entry = atlas.allocate_and_copy(row_w, row_h, 0, 0, &rgba);
            assert!(entry.is_some());
        }
        assert_eq!(atlas.height, 4096);
        assert!(atlas.fill_ratio() > 0.85);

        // Simulate finish_prepare resetting recreate_gpu_texture before next frame's clear.
        atlas.recreate_gpu_texture = false;
        atlas.dirty_rects.clear();
        atlas.clear();

        assert_eq!(atlas.height, 4096);
        assert_eq!(atlas.fill_ratio(), 0.0);
        assert!(atlas.entries.is_empty());
        assert!(!atlas.recreate_gpu_texture);
        assert_eq!(atlas.dirty_rects, vec![[0, 0, atlas.width, 4096]]);
        assert_eq!(
            atlas.pixels.len(),
            usize::try_from(atlas.width * 4096 * 4).unwrap_or(0)
        );
    }

    #[test]
    fn large_coalesced_callback_grows_staging_buffers_without_extra_locks() {
        let Some(mut engine) = DirectWriteEngine::new(None) else {
            return;
        };
        let shaped = engine.shape_run(
            FontSlot::Proportional,
            "Coalesced Batch Glyph",
            18.0,
            400.0,
            18.0,
            false,
        );
        let mut base_requests = Vec::new();
        let mut cursor_x = 8.0_f32;
        for cluster in shaped.clusters.iter() {
            if let ClusterShape::Glyphs {
                face_id,
                em_size_px,
                glyph_start,
                glyph_end,
            } = cluster.shape
            {
                let em_q8 = quantize_q8(em_size_px);
                for g in shaped.cluster_glyphs(glyph_start, glyph_end) {
                    let (x_int, bin) = SubpixelBin::from_pos(cursor_x + g.x_offset_px);
                    base_requests.push(GlyphDrawRequest {
                        face_id,
                        glyph_id: g.glyph_id,
                        em_size_q8: em_q8,
                        bin,
                        x_int_px: x_int,
                        y_int_px: 24,
                        color: Color32::WHITE,
                    });
                    cursor_x += g.advance_px;
                }
            }
        }
        assert!(!base_requests.is_empty());

        // Replicate into a large >2000-glyph coalesced callback exceeding INITIAL_VERTEX_CAPACITY.
        let mut large_requests = Vec::with_capacity(2_200);
        for row in 0..120_i32 {
            for req in &base_requests {
                let mut r = *req;
                r.y_int_px += row * 20;
                large_requests.push(r);
            }
        }
        assert!(large_requests.len() > INITIAL_VERTEX_CAPACITY / 4);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let Some(Ok(adapter)) =
            block_on_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
        else {
            return;
        };
        let dual_src_supported = adapter
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        let required_features = if dual_src_supported {
            wgpu::Features::DUAL_SOURCE_BLENDING
        } else {
            wgpu::Features::empty()
        };
        let Some(Ok((device, queue))) =
            block_on_ready(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("dwrite_gpu_large_batch_device"),
                required_features,
                ..Default::default()
            }))
        else {
            return;
        };

        let engine_arc = Arc::new(Mutex::new(engine));
        let resources = DirectWriteGpuResources::new(
            &device,
            &queue,
            wgpu::TextureFormat::Bgra8Unorm,
            1,
            None,
            engine_arc,
            None,
        );
        let initial_v_cap = resources.vertex_capacity_bytes;
        let initial_i_cap = resources.index_capacity_bytes;
        let mut cb_resources = egui_wgpu::CallbackResources::default();
        cb_resources.insert(resources);

        let callback = DirectWritePaintCallback {
            frame_id: 1,
            batch_id: 0,
            is_high_contrast: false,
            glyphs: Arc::from(large_requests),
        };
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [800, 600],
            pixels_per_point: 1.0,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dwrite_large_batch_encoder"),
        });
        let _ = callback.prepare(
            &device,
            &queue,
            &screen_desc,
            &mut encoder,
            &mut cb_resources,
        );
        let _ = callback.finish_prepare(&device, &queue, &mut encoder, &mut cb_resources);

        let Some(res) = cb_resources.get::<DirectWriteGpuResources>() else {
            assert!(false, "Expected DirectWriteGpuResources");
            return;
        };
        assert!(res.vertex_capacity_bytes > initial_v_cap);
        assert!(res.index_capacity_bytes > initial_i_cap);
        let Some(range) = res.batch_ranges.get(&0) else {
            assert!(false, "Expected batch 0 range");
            return;
        };
        assert!(!range.is_empty());
        assert_eq!(
            usize::try_from(range.end - range.start).unwrap_or(0) * 4,
            res.index_upload_bytes.len()
        );
    }
}
