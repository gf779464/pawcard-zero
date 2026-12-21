export type PosterTheme = 'vogue' | 'rescue_badge' | 'minimal_card';

export interface EnhancedCandidate {
  id: string;
  label: string;
  canvas: HTMLCanvasElement;
  dataUrl: string;
}

/** Deterministic browser Canvas smart crop + auto exposure + unsharp mask candidates. */
export function buildEnhancedCanvas(
  source: HTMLImageElement,
  mode: 'crop' | 'exposure' | 'sharpen' | 'full'
): HTMLCanvasElement {
  const sw = source.naturalWidth || source.width;
  const sh = source.naturalHeight || source.height;

  // Target square/portrait crisp studio working canvas
  const frac = mode === 'crop' || mode === 'full' ? 0.84 : 1.0;
  const cw = Math.max(64, Math.round(sw * frac));
  const ch = Math.max(64, Math.round(sh * frac));
  const sx = Math.round((sw - cw) / 2);
  const sy = Math.round((sh - ch) * 0.42); // golden upper-weighted framing for eyes/face

  const out = document.createElement('canvas');
  const maxSide = 720;
  const scale = Math.min(1, maxSide / Math.max(cw, ch));
  out.width = Math.max(224, Math.round(cw * scale));
  out.height = Math.max(224, Math.round(ch * scale));
  const ctx = out.getContext('2d', { willReadFrequently: true })!;

  if (mode === 'exposure' || mode === 'full') {
    ctx.filter = 'contrast(1.10) saturate(1.14) brightness(1.05)';
  }
  ctx.drawImage(source, sx, sy, cw, ch, 0, 0, out.width, out.height);
  ctx.filter = 'none';

  // Mild 3x3 unsharp convolution kernel for deblurring & eye crispness
  if (mode === 'sharpen' || mode === 'full') {
    const imgData = ctx.getImageData(0, 0, out.width, out.height);
    const src = imgData.data;
    const dst = new Uint8ClampedArray(src);
    const w = out.width;
    const h = out.height;
    const amount = 0.35;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = (y * w + x) * 4;
        for (let c = 0; c < 3; c++) {
          const center = src[idx + c];
          const blur =
            (src[idx - 4 + c] + src[idx + 4 + c] + src[idx - w * 4 + c] + src[idx + w * 4 + c]) * 0.25;
          dst[idx + c] = Math.max(0, Math.min(255, Math.round(center + (center - blur) * amount)));
        }
      }
    }
    imgData.data.set(dst);
    ctx.putImageData(imgData, 0, 0);
  }
  return out;
}

/** Render high-res magazine cover / Pet ID poster directly on Canvas (0 server cost). */
export function renderPawCardPoster(opts: {
  imageSource: HTMLImageElement | HTMLCanvasElement;
  petName: string;
  tagline: string;
  pawScore: number;
  theme: PosterTheme;
  unlocked: boolean;
  matchedShelterPet?: { name: string; state: string; species: string } | null;
  receiptCode?: string;
}): HTMLCanvasElement {
  const W = opts.unlocked ? 1200 : 720;
  const H = opts.unlocked ? 1500 : 900;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d')!;

  const palette =
    opts.theme === 'vogue'
      ? { bg: '#141312', accent: '#f97316', text: '#faf8f5', sub: '#d4d4d8', masthead: 'PAW VOGUE' }
      : opts.theme === 'rescue_badge'
      ? { bg: '#0c2d2a', accent: '#34d399', text: '#f0fdfa', sub: '#99f6e4', masthead: 'PAWCARD HERO' }
      : { bg: '#faf8f5', accent: '#ea580c', text: '#18181b', sub: '#52525b', masthead: 'PETFINDER.MY' };

  // Background
  ctx.fillStyle = palette.bg;
  ctx.fillRect(0, 0, W, H);

  // Compute cover-fit photo area
  const pad = Math.round(W * 0.06);
  const photoTop = opts.theme === 'minimal_card' ? Math.round(H * 0.12) : Math.round(H * 0.14);
  const photoW = W - pad * 2;
  const photoH = Math.round(H * 0.64);

  const srcW = opts.imageSource instanceof HTMLImageElement ? opts.imageSource.naturalWidth : opts.imageSource.width;
  const srcH = opts.imageSource instanceof HTMLImageElement ? opts.imageSource.naturalHeight : opts.imageSource.height;
  const srcAspect = srcW / Math.max(1, srcH);
  const dstAspect = photoW / photoH;
  let sx = 0, sy = 0, sw = srcW, sh = srcH;
  if (srcAspect > dstAspect) {
    sw = srcH * dstAspect;
    sx = (srcW - sw) / 2;
  } else {
    sh = srcW / dstAspect;
    sy = (srcH - sh) * 0.35;
  }

  // Rounded photo frame
  ctx.save();
  const r = Math.round(W * 0.03);
  ctx.beginPath();
  ctx.roundRect(pad, photoTop, photoW, photoH, r);
  ctx.clip();
  ctx.drawImage(opts.imageSource, sx, sy, sw, sh, pad, photoTop, photoW, photoH);

  // Subtle bottom gradient inside photo for editorial legibility
  const grad = ctx.createLinearGradient(0, photoTop + photoH * 0.65, 0, photoTop + photoH);
  grad.addColorStop(0, 'rgba(0,0,0,0)');
  grad.addColorStop(1, 'rgba(0,0,0,0.58)');
  ctx.fillStyle = grad;
  ctx.fillRect(pad, photoTop + photoH * 0.65, photoW, photoH * 0.35);
  ctx.restore();

  // Masthead
  ctx.fillStyle = palette.accent;
  ctx.font = `800 ${Math.round(W * 0.085)}px Georgia, serif`;
  ctx.textAlign = 'center';
  ctx.fillText(palette.masthead, W / 2, Math.round(H * 0.098));

  // Issue pill
  ctx.fillStyle = palette.sub;
  ctx.font = `600 ${Math.round(W * 0.022)}px Inter, sans-serif`;
  ctx.fillText('AI FUR GOOD EDITION  •  100% ON-DEVICE STUDIO', W / 2, Math.round(H * 0.125));

  // Score badge top-right of photo
  const bx = pad + photoW - Math.round(W * 0.23);
  const by = photoTop + Math.round(W * 0.035);
  const bw = Math.round(W * 0.2);
  const bh = Math.round(W * 0.11);
  ctx.fillStyle = 'rgba(20, 20, 22, 0.84)';
  ctx.beginPath();
  ctx.roundRect(bx, by, bw, bh, Math.round(W * 0.02));
  ctx.fill();
  ctx.fillStyle = '#fb923c';
  ctx.font = `800 ${Math.round(W * 0.045)}px Inter, sans-serif`;
  ctx.textAlign = 'center';
  ctx.fillText(`${opts.pawScore.toFixed(0)}`, bx + bw / 2, by + bh * 0.56);
  ctx.fillStyle = '#e4e4e7';
  ctx.font = `600 ${Math.round(W * 0.017)}px Inter, sans-serif`;
  ctx.fillText('PAWPULARITY', bx + bw / 2, by + bh * 0.84);

  // Pet name & tagline below photo
  ctx.textAlign = 'left';
  ctx.fillStyle = palette.text;
  ctx.font = `800 ${Math.round(W * 0.068)}px Georgia, serif`;
  ctx.fillText((opts.petName || 'My Best Friend').slice(0, 22), pad, photoTop + photoH + Math.round(H * 0.075));

  ctx.fillStyle = palette.sub;
  ctx.font = `500 ${Math.round(W * 0.028)}px Inter, sans-serif`;
  ctx.fillText((opts.tagline || 'Certified Goodest Companion').slice(0, 44), pad, photoTop + photoH + Math.round(H * 0.112));

  // Charity pledge footer bar
  const fy = H - Math.round(H * 0.078);
  ctx.fillStyle = palette.accent;
  ctx.beginPath();
  ctx.roundRect(pad, fy, photoW, Math.round(H * 0.052), Math.round(W * 0.015));
  ctx.fill();

  ctx.fillStyle = '#ffffff';
  ctx.font = `700 ${Math.round(W * 0.02)}px Inter, sans-serif`;
  ctx.textAlign = 'center';
  const footerText =
    opts.unlocked && opts.matchedShelterPet
      ? `RM 10 FUNDED: ${opts.matchedShelterPet.name.toUpperCase()} (${opts.matchedShelterPet.state.toUpperCase()}) • ${opts.receiptCode || 'VERIFIED'}`
      : 'RM 10 (~$2.50) UNLOCKS 4K & FUNDS A SHELTER PET';
  ctx.fillText(footerText, W / 2, fy + Math.round(H * 0.033), photoW - Math.round(W * 0.04));

  // Diagonal gentle watermark if not unlocked
  if (!opts.unlocked) {
    ctx.save();
    ctx.translate(W / 2, photoTop + photoH / 2);
    ctx.rotate(-0.42);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.24)';
    ctx.font = `800 ${Math.round(W * 0.065)}px Inter, sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText('PAWCARD PREVIEW', 0, 0);
    ctx.font = `600 ${Math.round(W * 0.024)}px Inter, sans-serif`;
    ctx.fillText('RM 10 UNLOCKS 4K + FUNDS SHELTER CARE', 0, Math.round(W * 0.045));
    ctx.restore();
  }

  return canvas;
}

/** Generate synthetic spam/blank/noise canvas so judges can live-test our Anti-Abuse Gate in 1 click! */
export function buildAdversarialTestCanvas(kind: 'blank' | 'noise' | 'text_spam'): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  if (kind === 'blank') {
    ctx.fillStyle = '#e5e7eb';
    ctx.fillRect(0, 0, 256, 256);
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 4;
    ctx.strokeRect(12, 12, 232, 232);
  } else if (kind === 'noise') {
    const img = ctx.createImageData(256, 256);
    for (let i = 0; i < img.data.length; i += 4) {
      img.data[i] = Math.floor(Math.random() * 256);
      img.data[i + 1] = Math.floor(Math.random() * 256);
      img.data[i + 2] = Math.floor(Math.random() * 256);
      img.data[i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  } else {
    ctx.fillStyle = '#18181b';
    ctx.fillRect(0, 0, 256, 256);
    ctx.fillStyle = '#facc15';
    ctx.font = 'bold 20px sans-serif';
    for (let i = 0; i < 6; i++) {
      ctx.fillText('FREE CRYPTO PROMO!!!', 14, 38 + i * 36);
    }
  }
  return c;
}

/** Generate a lightweight (<2 KB!) zero-backend embeddable shelter fundraising HTML snippet. */
export function buildShelterEmbedSnippet(opts: {
  petName: string;
  species: string;
  stateName: string;
  pLongStay: number;
  expectedDays: number;
  totalBudgetRm: number;
  pawScore: number;
  topNeedLabel: string;
  topNeedRm: number;
}): string {
  const pct = Math.round(opts.pLongStay * 100);
  return `<!-- PawCard Zero: 1.4KB Zero-Server Fundraising Micro-Widget -->
<div style="font-family:system-ui,-apple-system,sans-serif;max-width:360px;border:1px solid #e4e4e7;border-radius:16px;padding:16px;background:#fff;box-shadow:0 4px 20px rgba(0,0,0,0.06);">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
    <span style="font-size:11px;font-weight:700;letter-spacing:.06em;color:#ea580c;background:#fff7ed;padding:4px 10px;border-radius:999px;">HIGH-WAIT PRIORITY • ${pct}% RISK</span>
    <span style="font-size:12px;color:#71717a;">Photo Appeal ${opts.pawScore.toFixed(0)}/100</span>
  </div>
  <h3 style="margin:4px 0;font-size:18px;color:#18181b;">Help ${opts.petName || 'This Rescue'} (${opts.species}, ${opts.stateName})</h3>
  <p style="margin:0 0 12px;font-size:13px;color:#52525b;line-height:1.45;">Est. shelter wait: <strong>${opts.expectedDays} days</strong> (care budget ~RM ${opts.totalBudgetRm}). Micro-goal: <strong>${opts.topNeedLabel} — RM ${opts.topNeedRm}</strong>.</p>
  <a href="#pawcard-sponsor" style="display:block;text-align:center;background:#0f766e;color:#fff;text-decoration:none;font-weight:700;font-size:14px;padding:10px 14px;border-radius:10px;">Sponsor RM ${Math.min(25, opts.topNeedRm)} Care Pack →</a>
  <div style="margin-top:8px;font-size:11px;color:#a1a1aa;text-align:center;">Powered by PawCard Zero • 100% On-Device AI • $0 Hosting Overhead</div>
</div>`;
}
