import React, { useState } from 'react';
import { BarChart3, CheckCircle2, DollarSign, Shield, Zap } from 'lucide-react';

export interface ScienceBundle {
  adoption: {
    cv_scheme: string;
    n_rows: number;
    n_unique_rescuers: number;
    browser_tiny_model_kb: number;
    browser_js_max_abs_diff: number;
    models: {
      model: string;
      long_stay_auc: number;
      long_stay_logloss: number;
      long_stay_brier: number;
      long_stay_ece: number;
      qwk_opt_thresh?: number;
    }[];
  };
  vision: {
    cv_scheme: string;
    n_images: number;
    tabular_only_baselines: { model: string; rmse: number; spearman_rho: number }[];
    vision_models: {
      backbone: string;
      oof_rmse: number;
      oof_spearman_rho: number;
      mean_flag_auc: number;
      onnx_benchmark: {
        fp32: { size_mb: number; val300_rmse: number; cpu_1thread_ms: number };
        int8: { size_mb: number; val300_rmse: number; cpu_1thread_ms: number; pt_mean_abs_diff: number };
        fp16w?: { size_mb: number; val300_rmse: number; cpu_1thread_ms: number; pt_mean_abs_diff: number };
      };
    }[];
    quantization_finding?: string;
  };
  uplift: {
    n_val_images: number;
    guarded_pawcard_mean_uplift: number;
    guarded_pawcard_p90_uplift: number;
    pct_images_improved_by_at_least_1pt: number;
    low_score_lt32_mean_uplift: number;
    blur_flagged_mean_uplift: number;
    scientific_caveat: string;
  };
  antiAbuse: {
    n_real_pet_photos: number;
    n_attack_uploads: number;
    precision: number;
    recall_attack_interception: number;
    f1: number;
    false_rejection_rate_pct: number;
    interception_by_attack_pct: Record<string, number>;
  };
}

interface Props {
  bundle: ScienceBundle | null;
}

export const ScienceLabTab: React.FC<Props> = ({ bundle }) => {
  const [mau, setMau] = useState(10000);
  const [convPct, setConvPct] = useState(3.0);

  // Interactive unit economics simulator
  const cloudApiCostUsd = Math.round(45 + mau * 3 * 0.008);
  const grossRaisedUsd = Math.round(mau * (convPct / 100) * 2.5);
  const netRaisedUsd = Math.round(grossRaisedUsd * 0.96);
  const netRaisedMyr = Math.round(netRaisedUsd * 4.4);

  if (!bundle) {
    return <div className="rounded-2xl bg-white p-8 text-center text-sm text-zinc-500">Loading verified Kaggle metrics...</div>;
  }

  return (
    <div className="space-y-6">
      {/* Interactive Unit Economics Simulator */}
      <div className="rounded-2xl border border-zinc-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-bold text-emerald-700">
              <DollarSign className="h-3.5 w-3.5" /> Budget Deployment Economics Simulator ($0/mo Static Edge)
            </div>
            <h2 className="mt-2 text-lg font-bold text-zinc-900">Operating Cost vs. Net Shelter Surplus</h2>
          </div>
          <span className="text-xs text-zinc-500">All models run client-side (Cloudflare Pages free tier = $0/mo)</span>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="rounded-xl bg-zinc-50 p-4">
            <label className="flex justify-between text-xs font-bold text-zinc-700">
              <span>Monthly Active Pet Owners (MAU)</span>
              <span className="text-orange-600">{mau.toLocaleString()}</span>
            </label>
            <input
              type="range"
              min={1000}
              max={100000}
              step={1000}
              value={mau}
              onChange={(e) => setMau(Number(e.target.value))}
              className="mt-2 w-full accent-orange-500"
            />
          </div>
          <div className="rounded-xl bg-zinc-50 p-4">
            <label className="flex justify-between text-xs font-bold text-zinc-700">
              <span>4K Pack Micro-Tip Conversion ($2.50 / RM 11)</span>
              <span className="text-teal-700">{convPct.toFixed(1)}%</span>
            </label>
            <input
              type="range"
              min={0.5}
              max={8}
              step={0.5}
              value={convPct}
              onChange={(e) => setConvPct(Number(e.target.value))}
              className="mt-2 w-full accent-teal-700"
            />
          </div>
        </div>

        <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-4">
          <div className="rounded-xl border border-blue-200 bg-blue-50/70 p-3.5">
            <div className="text-[11px] font-semibold text-blue-700">PawCard Zero Server + AI Cost</div>
            <div className="mt-1 text-2xl font-black text-blue-950">$0 / mo</div>
            <div className="text-[11px] text-blue-700">100% ONNX WASM + Static CDN</div>
          </div>
          <div className="rounded-xl border border-rose-200 bg-rose-50/70 p-3.5">
            <div className="text-[11px] font-semibold text-rose-700">Comparable Cloud GPU/VLM Burn</div>
            <div className="mt-1 text-2xl font-black text-rose-950">${cloudApiCostUsd.toLocaleString()} / mo</div>
            <div className="text-[11px] text-rose-700">Saved 100% via client-side inference</div>
          </div>
          <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5">
            <div className="text-[11px] font-semibold text-emerald-700">Net Funds to Shelters (USD)</div>
            <div className="mt-1 text-2xl font-black text-emerald-950">${netRaisedUsd.toLocaleString()} / mo</div>
            <div className="text-[11px] text-emerald-700">After ~4% local FPX/eWallet rail fee</div>
          </div>
          <div className="rounded-xl border border-teal-200 bg-teal-50/70 p-3.5">
            <div className="text-[11px] font-semibold text-teal-700">Equivalent Malaysian Ringgit</div>
            <div className="mt-1 text-2xl font-black text-teal-950">RM {netRaisedMyr.toLocaleString()}</div>
            <div className="text-[11px] text-teal-700">≈ {Math.round(netRaisedMyr / 5).toLocaleString()} shelter care-days/mo</div>
          </div>
        </div>
      </div>

      {/* Verified Metrics Tables */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Adoption CV */}
        <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm">
          <h3 className="flex items-center gap-2 text-sm font-bold text-zinc-900">
            <BarChart3 className="h-4 w-4 text-teal-700" /> 1. Rescuer-Grouped Adoption Model ({bundle.adoption.n_rows.toLocaleString()} pets)
          </h3>
          <p className="mt-1 text-xs text-zinc-500">
            {bundle.adoption.cv_scheme}. Browser Tiny-Tree JS export = <strong>{bundle.adoption.browser_tiny_model_kb} KB</strong> (max Python-vs-JS diff {bundle.adoption.browser_js_max_abs_diff.toExponential(2)}).
          </p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-zinc-200 text-zinc-500">
                <tr>
                  <th className="py-2 pr-2">Model</th>
                  <th className="py-2 px-2">AUC</th>
                  <th className="py-2 px-2">Brier</th>
                  <th className="py-2 pl-2">ECE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {bundle.adoption.models.map((m) => (
                  <tr key={m.model}>
                    <td className="py-2 pr-2 font-medium text-zinc-800">{m.model}</td>
                    <td className="py-2 px-2 font-bold text-teal-700">{m.long_stay_auc.toFixed(4)}</td>
                    <td className="py-2 px-2">{m.long_stay_brier.toFixed(4)}</td>
                    <td className="py-2 pl-2">{m.long_stay_ece.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Vision + ONNX Quantization */}
        <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm">
          <h3 className="flex items-center gap-2 text-sm font-bold text-zinc-900">
            <Zap className="h-4 w-4 text-orange-500" /> 2. Multi-Task Vision & ONNX INT8 Pareto ({bundle.vision.n_images.toLocaleString()} images)
          </h3>
          <p className="mt-1 text-xs text-zinc-500">
            Honest finding: 12 binary flags alone achieve RMSE <strong>{bundle.vision.tabular_only_baselines[2]?.rmse.toFixed(2)}</strong> vs constant mean <strong>{bundle.vision.tabular_only_baselines[0]?.rmse.toFixed(2)}</strong> — visual pixels carry the true signal.
          </p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-zinc-200 text-zinc-500">
                <tr>
                  <th className="py-2 pr-2">Backbone</th>
                  <th className="py-2 px-2">5F RMSE</th>
                  <th className="py-2 px-2">12-Flag AUC</th>
                  <th className="py-2 px-2">FP16W Size</th>
                  <th className="py-2 pl-2">1T CPU</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {bundle.vision.vision_models.map((vm) => {
                  const chosen = vm.onnx_benchmark.fp16w ?? vm.onnx_benchmark.int8;
                  return (
                    <tr key={vm.backbone}>
                      <td className="py-2 pr-2 font-medium text-zinc-800">{vm.backbone}</td>
                      <td className="py-2 px-2 font-bold text-orange-600">{vm.oof_rmse.toFixed(2)}</td>
                      <td className="py-2 px-2">{vm.mean_flag_auc.toFixed(3)}</td>
                      <td className="py-2 px-2 font-bold text-emerald-700">{chosen.size_mb} MB</td>
                      <td className="py-2 pl-2">{chosen.cpu_1thread_ms} ms</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {bundle.vision.quantization_finding && (
            <p className="mt-2.5 text-[11px] leading-relaxed text-zinc-600">
              <strong>Quantization Ablation:</strong> {bundle.vision.quantization_finding}
            </p>
          )}
        </div>

        {/* Counterfactual Uplift & Anti-Abuse */}
        <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm">
          <h3 className="flex items-center gap-2 text-sm font-bold text-zinc-900">
            <CheckCircle2 className="h-4 w-4 text-emerald-600" /> 3. Pixel-Space Counterfactual Photo Uplift (n={bundle.uplift.n_val_images})
          </h3>
          <div className="mt-3 grid grid-cols-3 gap-2 text-center">
            <div className="rounded-xl bg-emerald-50 p-3">
              <div className="text-xl font-black text-emerald-800">+{bundle.uplift.guarded_pawcard_mean_uplift}</div>
              <div className="text-[11px] text-emerald-700">Mean Guarded Uplift</div>
            </div>
            <div className="rounded-xl bg-teal-50 p-3">
              <div className="text-xl font-black text-teal-800">+{bundle.uplift.low_score_lt32_mean_uplift}</div>
              <div className="text-[11px] text-teal-700">Low-Score (&lt;32) Uplift</div>
            </div>
            <div className="rounded-xl bg-orange-50 p-3">
              <div className="text-xl font-black text-orange-800">{bundle.uplift.pct_images_improved_by_at_least_1pt}%</div>
              <div className="text-[11px] text-orange-700">Photos Improved ≥+1 pt</div>
            </div>
          </div>
          <p className="mt-3 text-xs leading-relaxed text-zinc-600">
            <strong>Scientific Honesty Note:</strong> {bundle.uplift.scientific_caveat}
          </p>
        </div>

        {/* Anti-Abuse Gate */}
        <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm">
          <h3 className="flex items-center gap-2 text-sm font-bold text-zinc-900">
            <Shield className="h-4 w-4 text-rose-600" /> 4. 3-Layer Client-Side Anti-Abuse Benchmark (500 uploads)
          </h3>
          <div className="mt-2 flex flex-wrap gap-3 text-xs">
            <span className="rounded-lg bg-emerald-50 px-2.5 py-1 font-bold text-emerald-800">
              F1: {bundle.antiAbuse.f1.toFixed(3)}
            </span>
            <span className="rounded-lg bg-blue-50 px-2.5 py-1 font-bold text-blue-800">
              Attack Recall: {(bundle.antiAbuse.recall_attack_interception * 100).toFixed(1)}%
            </span>
            <span className="rounded-lg bg-zinc-100 px-2.5 py-1 font-bold text-zinc-700">
              Real-Pet False Reject: {bundle.antiAbuse.false_rejection_rate_pct}%
            </span>
          </div>
          <div className="mt-3 space-y-1.5">
            {Object.entries(bundle.antiAbuse.interception_by_attack_pct).map(([k, v]) => (
              <div key={k} className="flex items-center gap-2 text-xs">
                <span className="w-40 capitalize text-zinc-600">{k.replace(/_/g, ' ')}</span>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-zinc-100">
                  <div className="h-full rounded-full bg-orange-500" style={{ width: `${v}%` }} />
                </div>
                <span className="w-12 text-right font-bold text-zinc-800">{v}%</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
