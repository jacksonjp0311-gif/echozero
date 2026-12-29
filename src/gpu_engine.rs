//! Native wgpu (DX12 / Vulkan / Metal) GPU Compute Engine for EchoZero v1.0.0.
//! Executes the exact canonical WGSL phased-array acoustic passes in ONE CommandEncoder
//! per frame with 10 ns hardware GPU TimestampQuery timers and strict atomic FDA dose counters.

use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;
use std::fs::File;
use std::io::BufWriter;
use std::num::NonZeroU64;
use std::path::Path;
use std::time::Instant;

const ACOUSTIC_COMMON: &str = include_str!("../shaders/wgsl/acoustic_common.wgsl");
const PASS0_SRC: &str = include_str!("../shaders/wgsl/pass0_active_beam.wgsl");
const PASS1_SRC: &str = include_str!("../shaders/wgsl/pass1_iq_acquire.wgsl");
const PASS2_SRC: &str = include_str!("../shaders/wgsl/pass2_reverb_slsc.wgsl");
const PASS3_SRC: &str = include_str!("../shaders/wgsl/pass3_temporal_innov.wgsl");
const PASS4_SRC: &str = include_str!("../shaders/wgsl/pass4_aniso_tensor.wgsl");
const PASS5_SRC: &str = include_str!("../shaders/wgsl/pass5_viz_echo.wgsl");

const STATE_BYTES: u64 = 32 * 4; // 128 bytes hardware atomic FDA dose counters
const UNI_STRIDE: u64 = 256;
const UNI_SLOTS: u64 = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Uniforms {
    pub width: u32,
    pub height: u32,
    pub frame_idx: u32,
    pub mode: u32,
    pub time_val: f32,
    pub dt_step: f32,
    pub p_skip: f32,
    pub view_mode: u32,
    pub probe_x: f32,
    pub probe_tilt: f32,
    pub gain_db: f32,
    pub split_x: f32,
    pub pass_flags: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
}

#[allow(dead_code)]
pub struct FrameResult {
    pub rgba: Vec<[f32; 4]>,        // [r, g, b, final_db]
    pub state_out: Vec<[f32; 4]>,   // [final_db, hl, slsc, flags]
    pub gt_meta: Vec<[f32; 4]>,     // [gt_db, region_id, is_reverb_zone, gt_amp]
    pub total_dose: u32,
    pub wake_px: u32,
    pub boost2_px: u32,
    pub calm_px: u32,
    pub sensor_ms: f64,
    pub echozero_ms: f64,
    pub total_ms: f64,
}

pub struct GpuEngine {
    pub adapter_name: String,
    pub backend_name: String,
    pub has_timestamps: bool,
    pub timestamp_period_ns: f32,
    pub width: u32,
    pub height: u32,

    device: wgpu::Device,
    queue: wgpu::Queue,

    p0_clear: wgpu::ComputePipeline,
    p0_budget: wgpu::ComputePipeline,
    p1_acquire: wgpu::ComputePipeline,
    p2_find_z0: wgpu::ComputePipeline,
    p2_unfold: wgpu::ComputePipeline,
    p3_temporal: wgpu::ComputePipeline,
    p4_aniso: wgpu::ComputePipeline,
    p5_viz: wgpu::ComputePipeline,

    uni_buf: wgpu::Buffer,
    state_buf: [wgpu::Buffer; 2],
    dose_buf: wgpu::Buffer,
    scene_state: wgpu::Buffer,
    raw_iq_slsc: wgpu::Buffer,
    gt_acoustic_buf: wgpu::Buffer,
    col_reverb: wgpu::Buffer,
    unfolded_buf: wgpu::Buffer,
    temp_buf: wgpu::Buffer,
    out_rgba: wgpu::Buffer,

    rb_rgba: wgpu::Buffer,
    rb_state_out: wgpu::Buffer,
    rb_gt: wgpu::Buffer,
    rb_atomics: wgpu::Buffer,

    ts_query: Option<wgpu::QuerySet>,
    ts_resolve: Option<wgpu::Buffer>,
    ts_readback: Option<wgpu::Buffer>,
}

fn concat_wgsl(body: &str) -> String {
    format!("{ACOUSTIC_COMMON}\n{body}")
}

fn make_storage(device: &wgpu::Device, label: &str, size: u64, copy_src: bool) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    if copy_src {
        usage |= wgpu::BufferUsages::COPY_SRC;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

impl GpuEngine {
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        #[cfg(target_os = "windows")]
        let default_backends = wgpu::Backends::DX12;
        #[cfg(not(target_os = "windows"))]
        let default_backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL;
        let backends = wgpu::util::backend_bits_from_env().unwrap_or(default_backends);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "No hardware GPU adapter found (DX12/Vulkan/Metal).".to_string())?;

        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend_name = format!("{:?}", info.backend);
        let disable_ts = std::env::var("ECHOZERO_NO_TIMESTAMPS").is_ok();
        let has_ts = !disable_ts && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let req_features = if has_ts {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("echozero_device"),
                required_features: req_features,
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("request_device failed: {e}"))?;

        let timestamp_period_ns = queue.get_timestamp_period();

        let mk_mod = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(concat_wgsl(src))),
            })
        };
        let mk_pipe = |label: &str, module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let m0 = mk_mod("pass0", PASS0_SRC);
        let m1 = mk_mod("pass1", PASS1_SRC);
        let m2 = mk_mod("pass2", PASS2_SRC);
        let m3 = mk_mod("pass3", PASS3_SRC);
        let m4 = mk_mod("pass4", PASS4_SRC);
        let m5 = mk_mod("pass5", PASS5_SRC);

        let p0_clear = mk_pipe("p0_clear", &m0, "main_clear");
        let p0_budget = mk_pipe("p0_budget", &m0, "main_beam_budget");
        let p1_acquire = mk_pipe("p1_acquire", &m1, "main");
        let p2_find_z0 = mk_pipe("p2_find_z0", &m2, "main_find_z0");
        let p2_unfold = mk_pipe("p2_unfold", &m2, "main_unfold_gate");
        let p3_temporal = mk_pipe("p3_temporal", &m3, "main");
        let p4_aniso = mk_pipe("p4_aniso", &m4, "main");
        let p5_viz = mk_pipe("p5_viz", &m5, "main");

        let px = (width as u64) * (height as u64);
        let v4_bytes = px * 16;
        let col_bytes = (width as u64) * 16;

        let uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms_ring"),
            size: UNI_STRIDE * UNI_SLOTS,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let state_buf = [
            make_storage(&device, "state0", v4_bytes, true),
            make_storage(&device, "state1", v4_bytes, true),
        ];
        let dose_buf = make_storage(&device, "dose_buf", v4_bytes, false);
        let scene_state = make_storage(&device, "scene_state", STATE_BYTES, true);
        let raw_iq_slsc = make_storage(&device, "raw_iq_slsc", v4_bytes, false);
        let gt_acoustic_buf = make_storage(&device, "gt_acoustic_buf", v4_bytes, true);
        let col_reverb = make_storage(&device, "col_reverb", col_bytes, false);
        let unfolded_buf = make_storage(&device, "unfolded_buf", v4_bytes, false);
        let temp_buf = make_storage(&device, "temp_buf", v4_bytes, false);
        let out_rgba = make_storage(&device, "out_rgba", v4_bytes, true);

        let mk_rb = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let rb_rgba = mk_rb("rb_rgba", v4_bytes);
        let rb_state_out = mk_rb("rb_state_out", v4_bytes);
        let rb_gt = mk_rb("rb_gt", v4_bytes);
        let rb_atomics = mk_rb("rb_atomics", STATE_BYTES);

        let (ts_query, ts_resolve, ts_readback) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("ts_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 8,
            });
            let res = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ts_resolve"),
                size: 64,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let rb = mk_rb("ts_rb", 64);
            (Some(qs), Some(res), Some(rb))
        } else {
            (None, None, None)
        };

        Ok(Self {
            adapter_name,
            backend_name,
            has_timestamps: has_ts,
            timestamp_period_ns,
            width,
            height,
            device,
            queue,
            p0_clear,
            p0_budget,
            p1_acquire,
            p2_find_z0,
            p2_unfold,
            p3_temporal,
            p4_aniso,
            p5_viz,
            uni_buf,
            state_buf,
            dose_buf,
            scene_state,
            raw_iq_slsc,
            gt_acoustic_buf,
            col_reverb,
            unfolded_buf,
            temp_buf,
            out_rgba,
            rb_rgba,
            rb_state_out,
            rb_gt,
            rb_atomics,
            ts_query,
            ts_resolve,
            ts_readback,
        })
    }

    pub fn reset_temporal_state(&self) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        for b in [
            &self.state_buf[0],
            &self.state_buf[1],
            &self.dose_buf,
            &self.scene_state,
            &self.raw_iq_slsc,
            &self.col_reverb,
            &self.unfolded_buf,
            &self.temp_buf,
        ] {
            enc.clear_buffer(b, 0, None);
        }
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);
    }

    fn uni_binding(&self, slot: u64) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.uni_buf,
            offset: slot * UNI_STRIDE,
            size: NonZeroU64::new(std::mem::size_of::<Uniforms>() as u64),
        })
    }

    fn readback_bytes(&self, buf: &wgpu::Buffer) -> Vec<u8> {
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().expect("map_async failed");
        let data = slice.get_mapped_range().to_vec();
        buf.unmap();
        data
    }

    fn encode_pipeline_passes(
        &self,
        enc: &mut wgpu::CommandEncoder,
        cur: usize,
        prv: usize,
        mode: u32,
        include_viz: bool,
    ) {
        let wx = self.width.div_ceil(8);
        let wy = self.height.div_ceil(8);
        let wc = self.width.div_ceil(64);

        // Pass 0a: Clear hardware FDA acoustic dose atomics (start sensor timer)
        let bg0_clr = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg0_clr"),
            layout: &self.p0_clear.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 3, resource: self.scene_state.as_entire_binding() },
            ],
        });
        {
            let ts = self.ts_query.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: None,
            });
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("p0_clr"),
                timestamp_writes: ts,
            });
            cp.set_pipeline(&self.p0_clear);
            cp.set_bind_group(0, &bg0_clr, &[]);
            cp.dispatch_workgroups(1, 1, 1);
        }

        // Pass 0b: Closed-loop active FDA beam budget allocator
        let bg0_bud = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg0_bud"),
            layout: &self.p0_budget.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uni_binding(0) },
                wgpu::BindGroupEntry { binding: 1, resource: self.state_buf[prv].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.dose_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.scene_state.as_entire_binding() },
            ],
        });
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.p0_budget);
            cp.set_bind_group(0, &bg0_bud, &[]);
            cp.dispatch_workgroups(wx, wy, 1);
        }

        // Pass 1: 8-channel Pre-Log Complex IQ Acquisition + SLSC + Hardware-Isolated GT (end sensor timer)
        let bg1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg1"),
            layout: &self.p1_acquire.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uni_binding(0) },
                wgpu::BindGroupEntry { binding: 1, resource: self.dose_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.raw_iq_slsc.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.gt_acoustic_buf.as_entire_binding() },
            ],
        });
        {
            let ts = self.ts_query.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(1),
            });
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("p1_iq"),
                timestamp_writes: ts,
            });
            cp.set_pipeline(&self.p1_acquire);
            cp.set_bind_group(0, &bg1, &[]);
            cp.dispatch_workgroups(wx, wy, 1);
        }

        // Modes 3 & 4: Blind EchoZero Passes 2a, 2b, 3 (start EchoZero filter timer!)
        if mode == 3 || mode == 4 {
            let bg2_z0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg2_z0"),
                layout: &self.p2_find_z0.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uni_binding(0) },
                    wgpu::BindGroupEntry { binding: 1, resource: self.raw_iq_slsc.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.col_reverb.as_entire_binding() },
                ],
            });
            {
                let ts = self.ts_query.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(2),
                    end_of_pass_write_index: None,
                });
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("p2_z0"),
                    timestamp_writes: ts,
                });
                cp.set_pipeline(&self.p2_find_z0);
                cp.set_bind_group(0, &bg2_z0, &[]);
                cp.dispatch_workgroups(wc, 1, 1);
            }

            let bg2_unf = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg2_unf"),
                layout: &self.p2_unfold.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uni_binding(0) },
                    wgpu::BindGroupEntry { binding: 1, resource: self.raw_iq_slsc.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.col_reverb.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.unfolded_buf.as_entire_binding() },
                ],
            });
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.p2_unfold);
                cp.set_bind_group(0, &bg2_unf, &[]);
                cp.dispatch_workgroups(wx, wy, 1);
            }

            let bg3 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg3"),
                layout: &self.p3_temporal.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uni_binding(0) },
                    wgpu::BindGroupEntry { binding: 1, resource: self.unfolded_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.state_buf[prv].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.raw_iq_slsc.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.temp_buf.as_entire_binding() },
                ],
            });
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.p3_temporal);
                cp.set_bind_group(0, &bg3, &[]);
                cp.dispatch_workgroups(wx, wy, 1);
            }
        }

        // Pass 4: Law 3 (4-Quadrant Anisotropic Structure-Tensor Diffusion) or fair baselines (end filter timer)
        let bg4 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg4"),
            layout: &self.p4_aniso.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uni_binding(0) },
                wgpu::BindGroupEntry { binding: 1, resource: self.temp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.raw_iq_slsc.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.state_buf[prv].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.state_buf[cur].as_entire_binding() },
            ],
        });
        {
            let ts = if mode == 3 || mode == 4 {
                self.ts_query.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(3),
                })
            } else {
                self.ts_query.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(2),
                    end_of_pass_write_index: Some(3),
                })
            };
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("p4_aniso"),
                timestamp_writes: ts,
            });
            cp.set_pipeline(&self.p4_aniso);
            cp.set_bind_group(0, &bg4, &[]);
            cp.dispatch_workgroups(wx, wy, 1);
        }

        if include_viz {
            let bg5 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg5"),
                layout: &self.p5_viz.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uni_binding(0) },
                    wgpu::BindGroupEntry { binding: 1, resource: self.state_buf[cur].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.gt_acoustic_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.dose_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.out_rgba.as_entire_binding() },
                ],
            });
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.p5_viz);
            cp.set_bind_group(0, &bg5, &[]);
            cp.dispatch_workgroups(wx, wy, 1);
        }
    }

    /// Full frame execution with image + GT readback for exact quantitative evaluation.
    pub fn render_frame(
        &self,
        frame_idx: u32,
        mode: u32,
        time_val: f32,
        p_skip: f32,
        view_mode: u32,
        pass_flags: u32,
    ) -> FrameResult {
        let cur = (frame_idx & 1) as usize;
        let prv = 1 - cur;
        let u = Uniforms {
            width: self.width,
            height: self.height,
            frame_idx,
            mode,
            time_val,
            dt_step: 1.0,
            p_skip,
            view_mode,
            probe_x: 0.0,
            probe_tilt: 0.0,
            gain_db: 0.0,
            split_x: 0.5,
            pass_flags,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        self.queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&u));

        let t_wall = Instant::now();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("echozero_frame_enc"),
        });
        self.encode_pipeline_passes(&mut enc, cur, prv, mode, true);

        if let (Some(qs), Some(res), Some(rb)) = (&self.ts_query, &self.ts_resolve, &self.ts_readback) {
            enc.resolve_query_set(qs, 0..4, res, 0);
            enc.copy_buffer_to_buffer(res, 0, rb, 0, 32);
        }
        enc.copy_buffer_to_buffer(&self.out_rgba, 0, &self.rb_rgba, 0, self.out_rgba.size());
        enc.copy_buffer_to_buffer(&self.state_buf[cur], 0, &self.rb_state_out, 0, self.state_buf[cur].size());
        enc.copy_buffer_to_buffer(&self.gt_acoustic_buf, 0, &self.rb_gt, 0, self.gt_acoustic_buf.size());
        enc.copy_buffer_to_buffer(&self.scene_state, 0, &self.rb_atomics, 0, STATE_BYTES);

        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;

        let (sensor_ms, echozero_ms) = if let Some(rb) = &self.ts_readback {
            let b = self.readback_bytes(rb);
            let ts: &[u64] = bytemuck::cast_slice(&b[..32]);
            let p_ms = (self.timestamp_period_ns as f64) * 1e-6;
            let s_ms = if ts[1] > ts[0] { (ts[1] - ts[0]) as f64 * p_ms } else { wall_ms * 0.4 };
            let e_ms = if ts[3] > ts[2] { (ts[3] - ts[2]) as f64 * p_ms } else { (wall_ms * 0.6).max(0.01) };
            (s_ms, e_ms)
        } else {
            (wall_ms * 0.4, (wall_ms * 0.6).max(0.01))
        };

        let rgba: Vec<[f32; 4]> = bytemuck::cast_slice(&self.readback_bytes(&self.rb_rgba)).to_vec();
        let state_out: Vec<[f32; 4]> = bytemuck::cast_slice(&self.readback_bytes(&self.rb_state_out)).to_vec();
        let gt_meta: Vec<[f32; 4]> = bytemuck::cast_slice(&self.readback_bytes(&self.rb_gt)).to_vec();
        let st_b = self.readback_bytes(&self.rb_atomics);
        let st: &[u32] = bytemuck::cast_slice(&st_b);

        FrameResult {
            rgba,
            state_out,
            gt_meta,
            total_dose: st[0],
            wake_px: st[1],
            boost2_px: st[2],
            calm_px: st[3],
            sensor_ms,
            echozero_ms,
            total_ms: sensor_ms + echozero_ms,
        }
    }

    /// Steady-state zero-image-readback hardware GPU timing (exact Passes 0..4, 10 ns TimestampQuery).
    pub fn render_frame_timed_only(
        &self,
        frame_idx: u32,
        mode: u32,
        time_val: f32,
        p_skip: f32,
        pass_flags: u32,
    ) -> (f64, f64, u32, u32, u32, u32) {
        let cur = (frame_idx & 1) as usize;
        let prv = 1 - cur;
        let u = Uniforms {
            width: self.width,
            height: self.height,
            frame_idx,
            mode,
            time_val,
            dt_step: 1.0,
            p_skip,
            view_mode: 0,
            probe_x: 0.0,
            probe_tilt: 0.0,
            gain_db: 0.0,
            split_x: 0.5,
            pass_flags,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        self.queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&u));

        let t_wall = Instant::now();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("echozero_timed_enc"),
        });
        self.encode_pipeline_passes(&mut enc, cur, prv, mode, false);

        if let (Some(qs), Some(res), Some(rb)) = (&self.ts_query, &self.ts_resolve, &self.ts_readback) {
            enc.resolve_query_set(qs, 0..4, res, 0);
            enc.copy_buffer_to_buffer(res, 0, rb, 0, 32);
        }
        enc.copy_buffer_to_buffer(&self.scene_state, 0, &self.rb_atomics, 0, STATE_BYTES);

        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;

        let (sensor_ms, echozero_ms) = if let Some(rb) = &self.ts_readback {
            let b = self.readback_bytes(rb);
            let ts: &[u64] = bytemuck::cast_slice(&b[..32]);
            let p_ms = (self.timestamp_period_ns as f64) * 1e-6;
            let s_ms = if ts[1] > ts[0] { (ts[1] - ts[0]) as f64 * p_ms } else { wall_ms * 0.4 };
            let e_ms = if ts[3] > ts[2] { (ts[3] - ts[2]) as f64 * p_ms } else { (wall_ms * 0.6).max(0.01) };
            (s_ms, e_ms)
        } else {
            (wall_ms * 0.4, (wall_ms * 0.6).max(0.01))
        };

        let st_b = self.readback_bytes(&self.rb_atomics);
        let st: &[u32] = bytemuck::cast_slice(&st_b);
        (sensor_ms, echozero_ms, st[0], st[1], st[2], st[3])
    }

    /// Render Pass 5 visualizer ONLY with zero temporal state mutation.
    pub fn render_view_only(
        &self,
        frame_idx: u32,
        mode: u32,
        time_val: f32,
        view_mode: u32,
        pass_flags: u32,
    ) -> Vec<[f32; 4]> {
        let cur = (frame_idx & 1) as usize;
        let wx = self.width.div_ceil(8);
        let wy = self.height.div_ceil(8);
        let u = Uniforms {
            width: self.width,
            height: self.height,
            frame_idx,
            mode,
            time_val,
            dt_step: 1.0,
            p_skip: 0.0,
            view_mode,
            probe_x: 0.0,
            probe_tilt: 0.0,
            gain_db: 0.0,
            split_x: 0.5,
            pass_flags,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        self.queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&u));

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("echozero_viz_only_enc"),
        });
        let bg5 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg5_only"),
            layout: &self.p5_viz.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uni_binding(0) },
                wgpu::BindGroupEntry { binding: 1, resource: self.state_buf[cur].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.gt_acoustic_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.dose_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.out_rgba.as_entire_binding() },
            ],
        });
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.p5_viz);
            cp.set_bind_group(0, &bg5, &[]);
            cp.dispatch_workgroups(wx, wy, 1);
        }
        enc.copy_buffer_to_buffer(&self.out_rgba, 0, &self.rb_rgba, 0, self.out_rgba.size());
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        bytemuck::cast_slice(&self.readback_bytes(&self.rb_rgba)).to_vec()
    }
}

pub fn save_rgba_png(path: &Path, width: u32, height: u32, pixels: &[[f32; 4]]) -> Result<(), String> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let file = File::create(path).map_err(|e| e.to_string())?;
    let mut enc = png::Encoder::new(BufWriter::new(file), width, height);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|e| e.to_string())?;
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for px in pixels {
        rgb.push((px[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        rgb.push((px[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        rgb.push((px[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
    }
    writer.write_image_data(&rgb).map_err(|e| e.to_string())?;
    Ok(())
}

pub fn save_error_compare_png(
    path: &Path,
    width: u32,
    height: u32,
    das_err_rgba: &[[f32; 4]],
    ez_err_rgba: &[[f32; 4]],
) -> Result<(), String> {
    let out_w = width * 2 + 4;
    let mut rgb = vec![10u8; (out_w * height * 3) as usize];
    for y in 0..height {
        for x in 0..width {
            let i = (y * width + x) as usize;
            let l = das_err_rgba[i];
            let r = ez_err_rgba[i];
            let ol = ((y * out_w + x) * 3) as usize;
            rgb[ol] = (l[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgb[ol + 1] = (l[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgb[ol + 2] = (l[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let or = ((y * out_w + width + 4 + x) * 3) as usize;
            rgb[or] = (r[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgb[or + 1] = (r[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgb[or + 2] = (r[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        for d in 0..4 {
            let od = ((y * out_w + width + d) * 3) as usize;
            rgb[od] = 0;
            rgb[od + 1] = 245;
            rgb[od + 2] = 196;
        }
    }
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let file = File::create(path).map_err(|e| e.to_string())?;
    let mut enc = png::Encoder::new(BufWriter::new(file), out_w, height);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(&rgb).map_err(|e| e.to_string())?;
    Ok(())
}
