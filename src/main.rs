//! EchoZero v1.0.0 Native GPU Active Phased-Array Ultrasound & Acoustic Reverberation Unfolding CLI

mod gpu_engine;
mod receipts;

use clap::{Parser, Subcommand};
use gpu_engine::{save_error_compare_png, save_rgba_png, GpuEngine};
use receipts::{
    generate_proof_card_svg, seal_and_write_receipt, verify_receipt_file, BenchReceipt, ModeMetrics, WinsSummary,
};
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "echozero", version = "1.0.0", about = "Zero-neural-weight Active Phased-Array Ultrasound & Acoustic Reverberation Unfolding GPU Engine")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show detected hardware GPU adapter, backend, and 10 ns timestamp query support
    Info,
    /// Run live bare-metal GPU acoustic benchmark vs Raw DAS, Lee/Frost, and Temporal EMA
    Bench {
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[arg(long, default_value_t = 10)]
        frames: u32,
        #[arg(long, default_value_t = 3)]
        pass_flags: u32,
        #[arg(long, default_value = "bench_out")]
        out_dir: PathBuf,
        #[arg(long)]
        brief: bool,
    },
    /// Verify a canonical SHA-256 hardware benchmark receipt offline
    VerifyReceipt {
        receipt_path: PathBuf,
        #[arg(long)]
        brief: bool,
    },
}

fn compute_gcnr(inside: &[f32], bg: &[f32]) -> f64 {
    if inside.is_empty() || bg.is_empty() {
        return 0.0;
    }
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in inside.iter().chain(bg.iter()) {
        if v < lo { lo = v; }
        if v > hi { hi = v; }
    }
    if (hi - lo) < 1e-6 {
        return 0.0;
    }
    const BINS: usize = 64;
    let mut h_in = [0u64; BINS];
    let mut h_bg = [0u64; BINS];
    let inv = (BINS as f32) / (hi - lo);
    for &v in inside {
        let b = (((v - lo) * inv) as usize).min(BINS - 1);
        h_in[b] += 1;
    }
    for &v in bg {
        let b = (((v - lo) * inv) as usize).min(BINS - 1);
        h_bg[b] += 1;
    }
    let n_in = inside.len() as f64;
    let n_bg = bg.len() as f64;
    let mut ovl = 0.0f64;
    for b in 0..BINS {
        let p_in = (h_in[b] as f64) / n_in;
        let p_bg = (h_bg[b] as f64) / n_bg;
        ovl += p_in.min(p_bg);
    }
    (1.0 - ovl).clamp(0.0, 1.0)
}

fn eval_sequence(
    pred_seq: &[Vec<[f32; 4]>], // [final_db, hl, slsc, flags]
    gt_seq: &[Vec<[f32; 4]>],   // [gt_db, region_id, is_reverb_zone, gt_amp]
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let mut gcnr_sum = 0.0f64;
    let mut cnr_sum = 0.0f64;
    let mut rev_sum = 0.0f64;
    let mut rev_cnt = 0.0f64;
    let mut deep_sum = 0.0f64;
    let mut deep_cnt = 0.0f64;
    let mut calc_sum = 0.0f64;
    let mut calc_cnt = 0.0f64;
    let mut valve_sum = 0.0f64;
    let mut valve_cnt = 0.0f64;
    let mut snr_sum = 0.0f64;
    let mut frames_eval = 0.0f64;

    for t in 2..gt_seq.len() {
        let p = &pred_seq[t];
        let g = &gt_seq[t];
        let mut cyst_vals = Vec::with_capacity(g.len() / 16);
        let mut cbg_vals = Vec::with_capacity(g.len() / 12);
        let mut bg_lin_s1 = 0.0f64;
        let mut bg_lin_s2 = 0.0f64;
        let mut bg_lin_n = 0.0f64;

        for i in 0..g.len() {
            let pdb = p[i][0];
            let gdb = g[i][0];
            let rid = g[i][1];
            let is_rev = g[i][2] > 0.5;
            let err = (pdb - gdb).abs() as f64;

            if rid > 1.5 && rid < 2.5 {
                cyst_vals.push(pdb);
            } else if rid > 2.5 && rid < 3.25 {
                cbg_vals.push(pdb);
            } else if rid > 3.75 && rid < 4.5 {
                valve_sum += err;
                valve_cnt += 1.0;
            } else if rid > 4.5 && rid < 5.5 {
                deep_sum += err;
                deep_cnt += 1.0;
            } else if rid > 5.5 && rid < 6.5 {
                calc_sum += err;
                calc_cnt += 1.0;
            } else if rid > 8.5 && rid < 9.5 {
                let lin = 10.0_f64.powf((pdb as f64) / 20.0);
                bg_lin_s1 += lin;
                bg_lin_s2 += lin * lin;
                bg_lin_n += 1.0;
            }
            if is_rev {
                rev_sum += err;
                rev_cnt += 1.0;
            }
        }

        gcnr_sum += compute_gcnr(&cyst_vals, &cbg_vals);
        let mu_in = cyst_vals.iter().map(|&x| x as f64).sum::<f64>() / (cyst_vals.len().max(1) as f64);
        let mu_bg = cbg_vals.iter().map(|&x| x as f64).sum::<f64>() / (cbg_vals.len().max(1) as f64);
        let var_in = cyst_vals.iter().map(|&x| ((x as f64) - mu_in).powi(2)).sum::<f64>() / (cyst_vals.len().max(1) as f64);
        let var_bg = cbg_vals.iter().map(|&x| ((x as f64) - mu_bg).powi(2)).sum::<f64>() / (cbg_vals.len().max(1) as f64);
        cnr_sum += (mu_bg - mu_in).abs() / (0.5 * (var_in + var_bg) + 1e-4).sqrt();

        if bg_lin_n > 1.0 {
            let mu_l = bg_lin_s1 / bg_lin_n;
            let var_l = (bg_lin_s2 / bg_lin_n - mu_l * mu_l).max(1e-10);
            snr_sum += mu_l / var_l.sqrt();
        }
        frames_eval += 1.0;
    }

    let nf = frames_eval.max(1.0);
    (
        gcnr_sum / nf,
        cnr_sum / nf,
        rev_sum / rev_cnt.max(1.0),
        deep_sum / deep_cnt.max(1.0),
        calc_sum / calc_cnt.max(1.0),
        valve_sum / valve_cnt.max(1.0),
        snr_sum / nf,
    )
}

fn r2(v: f64) -> f64 { (v * 100.0).round() / 100.0 }
fn r3(v: f64) -> f64 { (v * 1000.0).round() / 1000.0 }
fn r4(v: f64) -> f64 { (v * 10000.0).round() / 10000.0 }

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Info => {
            let eng = GpuEngine::new(256, 200).expect("GPU init failed");
            println!(
                "echozero v1.0.0 | GPU: {} | Backend: {} | HardwareTimestamps: {} (period={:.2} ns)",
                eng.adapter_name, eng.backend_name, eng.has_timestamps, eng.timestamp_period_ns
            );
        }
        Cmd::VerifyReceipt { receipt_path, brief } => {
            match verify_receipt_file(&receipt_path) {
                Ok((valid, schema, rec, comp)) => {
                    let st = if valid { "VALID" } else { "INVALID" };
                    if brief {
                        println!("echozero verify-receipt | {} | {} | {}...", st, schema, &rec[..rec.len().min(16)]);
                    } else {
                        println!("status: {st}\nschema: {schema}\nrecorded: {rec}\ncomputed: {comp}");
                    }
                    if !valid {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("verify-receipt error: {e}");
                    std::process::exit(1);
                }
            }
        }
        Cmd::Bench {
            width,
            height,
            frames,
            pass_flags,
            out_dir,
            brief,
        } => {
            let eng = GpuEngine::new(width, height).expect("GPU init failed");
            fs::create_dir_all(&out_dir).expect("create out_dir");

            if !brief {
                println!(
                    "EchoZero v1.0.0 Active Phased-Array Ultrasound GPU Benchmark | {} ({}) | {}x{} x {}f Blind IQ | flags={}",
                    eng.adapter_name, eng.backend_name, width, height, frames, pass_flags
                );
            }

            // Warm up GPU boost clocks cleanly (24 zero-readback frames)
            eng.reset_temporal_state();
            for w in 0..24u32 {
                let _ = eng.render_frame_timed_only(w, 4, w as f32, 0.50, pass_flags);
            }

            let mode_defs: [(&str, u32); 5] = [
                ("0_raw_das_bmode", 0),
                ("1_lee_frost_despeckle", 1),
                ("2_temporal_ema", 2),
                ("3_echozero_passive_1dose", 3),
                ("4_echozero_active_closed_loop", 4),
            ];

            let px_total = (width as f64) * (height as f64);
            let show_frame = (frames - 2).max(2);
            let mut mode_metrics = Vec::new();
            let mut das_err_img: Option<Vec<[f32; 4]>> = None;
            let mut ez_err_img: Option<Vec<[f32; 4]>> = None;

            for (name, mid) in mode_defs {
                eng.reset_temporal_state();
                let mut pred_seq = Vec::with_capacity(frames as usize);
                let mut gt_seq = Vec::with_capacity(frames as usize);
                let mut total_dose: u64 = 0;
                let mut p_skip: f32 = 0.50;

                for t in 0..frames {
                    let fr = eng.render_frame(t, mid, t as f32, p_skip, 0, pass_flags);
                    total_dose += fr.total_dose as u64;
                    if mid == 4 && t >= 2 && fr.calm_px > 100 {
                        let cur_d = (fr.total_dose as f32) / (px_total as f32);
                        let ff = (2.0 * (fr.wake_px as f32) + 1.0 * (fr.boost2_px as f32)) / (fr.calm_px as f32);
                        p_skip = (0.55 * (p_skip + 2.20 * (cur_d - 0.935)) + 0.45 * (ff * 1.35)).clamp(0.10, 0.96);
                    }
                    if t == show_frame {
                        save_rgba_png(&out_dir.join(format!("{name}.png")), width, height, &fr.rgba).unwrap();
                        if mid == 0 {
                            let gt_rgba = eng.render_view_only(t, 5, t as f32, 0, pass_flags);
                            save_rgba_png(&out_dir.join("gt_acoustic.png"), width, height, &gt_rgba).unwrap();
                            das_err_img = Some(eng.render_view_only(t, 0, t as f32, 1, pass_flags));
                        } else if mid == 4 {
                            ez_err_img = Some(eng.render_view_only(t, 4, t as f32, 1, pass_flags));
                            let dm = eng.render_view_only(t, 4, t as f32, 2, pass_flags);
                            save_rgba_png(&out_dir.join("echozero_active_dose_map.png"), width, height, &dm).unwrap();
                            let sl = eng.render_view_only(t, 4, t as f32, 3, pass_flags);
                            save_rgba_png(&out_dir.join("echozero_slsc_reverb_overlay.png"), width, height, &sl).unwrap();
                            let q4 = eng.render_view_only(t, 4, t as f32, 4, pass_flags);
                            save_rgba_png(&out_dir.join("echozero_phase_quadrants.png"), width, height, &q4).unwrap();
                        }
                    }
                    pred_seq.push(fr.state_out);
                    gt_seq.push(fr.gt_meta);
                }

                // True steady-state on-GPU hardware latency with zero image readbacks or PNG pauses
                eng.reset_temporal_state();
                let mut t_pskip: f32 = 0.50;
                let mut s_ms_sum = 0.0f64;
                let mut e_ms_sum = 0.0f64;
                let mut steady = 0u32;
                for t in 0..24u32 {
                    let (sm, em, td, wpx, b2px, cpx) =
                        eng.render_frame_timed_only(t, mid, (t % frames) as f32, t_pskip, pass_flags);
                    if mid == 4 && t >= 2 && cpx > 100 {
                        let cur_d = (td as f32) / (px_total as f32);
                        let ff = (2.0 * (wpx as f32) + 1.0 * (b2px as f32)) / (cpx as f32);
                        t_pskip = (0.55 * (t_pskip + 2.20 * (cur_d - 0.935)) + 0.45 * (ff * 1.35)).clamp(0.10, 0.96);
                    }
                    if t >= 10 {
                        s_ms_sum += sm;
                        e_ms_sum += em;
                        steady += 1;
                    }
                }

                let (gcnr, cnr, rev, deep, calc, valve, snr) = eval_sequence(&pred_seq, &gt_seq);
                let mean_dose = (total_dose as f64) / (px_total * (frames as f64));
                let s_ms = s_ms_sum / (steady.max(1) as f64);
                let e_ms = e_ms_sum / (steady.max(1) as f64);
                let tot_ms = s_ms + e_ms;
                let fps = 1000.0 / tot_ms.max(0.01);

                let mm = ModeMetrics {
                    name: name.to_string(),
                    mean_fda_dose: r4(mean_dose),
                    gcnr: r3(gcnr),
                    cnr: r2(cnr),
                    reverb_mae_db: r2(rev),
                    deep_2z0_mae_db: r2(deep),
                    calc_0p5mm_mae_db: r2(calc),
                    beating_valve_mae_db: r2(valve),
                    speckle_snr: r2(snr),
                    sensor_ms: r3(s_ms),
                    echozero_ms: r3(e_ms),
                    total_ms: r3(tot_ms),
                    fps: (fps * 10.0).round() / 10.0,
                };
                if !brief {
                    println!(
                        "  {:30} | d={:.4} | gCNR={:.3} | CNR={:4.2} | Rev={:5.2}dB | D2={:4.2}dB | Calc={:4.2}dB | Val={:4.2}dB | SNR={:4.2} | {:.2}ms ({:.0}FPS)",
                        mm.name, mm.mean_fda_dose, mm.gcnr, mm.cnr, mm.reverb_mae_db,
                        mm.deep_2z0_mae_db, mm.calc_0p5mm_mae_db, mm.beating_valve_mae_db,
                        mm.speckle_snr, mm.echozero_ms, mm.fps
                    );
                }
                mode_metrics.push(mm);
            }

            if let (Some(de), Some(ee)) = (&das_err_img, &ez_err_img) {
                save_error_compare_png(&out_dir.join("error_compare_15db.png"), width, height, de, ee).unwrap();
            }

            let das = &mode_metrics[0];
            let ez = &mode_metrics[4];
            let wins = WinsSummary {
                gcnr_gain_pct: r2(((ez.gcnr - das.gcnr) / das.gcnr.max(1e-4)) * 100.0),
                cnr_gain_x: r2(ez.cnr / das.cnr.max(0.05)),
                reverb_suppression_x: r2(das.reverb_mae_db / ez.reverb_mae_db.max(0.05)),
                speckle_snr_gain_x: r2(ez.speckle_snr / das.speckle_snr.max(0.05)),
                calc_0p5mm_mae_db: ez.calc_0p5mm_mae_db,
                deep_2z0_mae_db: ez.deep_2z0_mae_db,
                beating_valve_mae_db: ez.beating_valve_mae_db,
                echozero_mean_fda_dose: ez.mean_fda_dose,
                echozero_ms: ez.echozero_ms,
                echozero_total_ms: ez.total_ms,
                echozero_fps: ez.fps,
            };

            let mut receipt = BenchReceipt {
                schema_version: "echozero.gpu_bench.v1".to_string(),
                version: "1.0.0".to_string(),
                gpu_adapter: eng.adapter_name.clone(),
                gpu_backend: eng.backend_name.clone(),
                timestamp_source: if eng.has_timestamps { "gpu_hardware_query".to_string() } else { "host_wall_clock".to_string() },
                width,
                height,
                frames,
                pass_flags,
                neural_weights_mb: 0.0,
                max_storage_buffers_per_pass: 4,
                gt_isolated_from_filter: true,
                modes: mode_metrics,
                wins_vs_das: wins,
                sha256: String::new(),
            };

            let rec_path = out_dir.join("echozero_gpu_bench_receipt.json");
            let sha = seal_and_write_receipt(&mut receipt, &rec_path).expect("seal receipt");
            let svg = generate_proof_card_svg(&receipt);
            fs::write(out_dir.join("echozero_gpu_proof_card.svg"), svg).expect("write svg");

            println!(
                "echozero bench v1.0 | {} ({}) | {}x{}x{}f | gCNR {:.3} (CNR {:.1}x) | Reverb {:.1}x | SNR {:.1}x | Filter {:.2} ms ({:.1} FPS) | dose={:.4} | sha256={}...",
                receipt.gpu_adapter, receipt.gpu_backend, width, height, frames,
                receipt.modes[4].gcnr, receipt.wins_vs_das.cnr_gain_x,
                receipt.wins_vs_das.reverb_suppression_x, receipt.wins_vs_das.speckle_snr_gain_x,
                receipt.wins_vs_das.echozero_ms, receipt.wins_vs_das.echozero_fps,
                receipt.wins_vs_das.echozero_mean_fda_dose, &sha[..16]
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_receipt_canonical_seal_and_tamper_rejection() {
        let dir = std::env::temp_dir().join("echozero_test_receipt");
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("test_receipt.json");
        let mut r = BenchReceipt {
            schema_version: "echozero.gpu_bench.v1".to_string(),
            version: "1.0.0".to_string(),
            gpu_adapter: "TestGPU".to_string(),
            gpu_backend: "Dx12".to_string(),
            timestamp_source: "gpu_hardware_query".to_string(),
            width: 320,
            height: 256,
            frames: 4,
            pass_flags: 3,
            neural_weights_mb: 0.0,
            max_storage_buffers_per_pass: 4,
            gt_isolated_from_filter: true,
            modes: vec![],
            wins_vs_das: WinsSummary {
                gcnr_gain_pct: 95.0,
                cnr_gain_x: 3.8,
                reverb_suppression_x: 4.0,
                speckle_snr_gain_x: 4.1,
                calc_0p5mm_mae_db: 0.2,
                deep_2z0_mae_db: 0.2,
                beating_valve_mae_db: 0.7,
                echozero_mean_fda_dose: 0.92,
                echozero_ms: 1.5,
                echozero_total_ms: 2.2,
                echozero_fps: 450.0,
            },
            sha256: String::new(),
        };
        let sha = seal_and_write_receipt(&mut r, &p).unwrap();
        assert_eq!(sha.len(), 64);
        let (ok, _, _, _) = verify_receipt_file(&p).unwrap();
        assert!(ok, "Valid sealed receipt must verify");
        let tampered = fs::read_to_string(&p).unwrap().replace("0.92", "0.50");
        fs::write(&p, tampered).unwrap();
        let (ok2, _, _, _) = verify_receipt_file(&p).unwrap();
        assert!(!ok2, "Tampered receipt MUST fail SHA-256 verification");
    }

    #[test]
    fn test_gpu_shaders_compile_and_enforce_fda_dose_cap() {
        let eng = GpuEngine::new(320, 256).expect("EchoZero GPU init");
        eng.reset_temporal_state();
        let px_total = (320 * 256) as f64;
        let mut p_skip = 0.50f32;
        let mut tot_dose = 0u64;
        let mut pred_seq = Vec::new();
        let mut gt_seq = Vec::new();
        for t in 0..8u32 {
            let fr = eng.render_frame(t, 4, t as f32, p_skip, 0, 3);
            tot_dose += fr.total_dose as u64;
            if t >= 2 && fr.calm_px > 100 {
                let cur_d = (fr.total_dose as f32) / (px_total as f32);
                let ff = (2.0 * (fr.wake_px as f32) + 1.0 * (fr.boost2_px as f32)) / (fr.calm_px as f32);
                p_skip = (0.55 * (p_skip + 2.20 * (cur_d - 0.935)) + 0.45 * (ff * 1.35)).clamp(0.10, 0.96);
            }
            pred_seq.push(fr.state_out);
            gt_seq.push(fr.gt_meta);
        }
        let mean_dose = (tot_dose as f64) / (px_total * 8.0);
        let (gcnr, _cnr, rev, deep, calc, _valve, _snr) = eval_sequence(&pred_seq, &gt_seq);
        println!("test_echozero_v1_gpu mean_fda_dose={mean_dose:.4} gcnr={gcnr:.3} rev={rev:.2}dB deep2z0={deep:.2}dB calc={calc:.2}dB");
        assert!(mean_dose <= 1.000, "Hardware FDA acoustic dose exceeded 1.000 cap: {mean_dose}");
        assert!(gcnr > 0.90, "Anechoic cyst gCNR too low: {gcnr}");
        assert!(deep < 1.5, "Real deep target at 2*z0 was falsely damaged: {deep} dB");
        assert!(calc < 1.5, "0.5mm micro-calcifications were blurred: {calc} dB");
    }
}
