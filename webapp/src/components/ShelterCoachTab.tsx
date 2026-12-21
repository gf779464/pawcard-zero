import React, { useMemo, useState } from 'react';
import { Check, Code2, Copy, ShieldAlert, Sparkles, Upload } from 'lucide-react';
import {
  analyzePetImage,
  predictShelterLongStayJS,
  ShelterIntakeInput,
  TinyLgbModel,
  VisionAnalysis,
} from '../lib/mlEngine';
import { buildShelterEmbedSnippet } from '../lib/posterStudio';

const STATES = [
  { id: 41326, name: 'Selangor' },
  { id: 41401, name: 'Kuala Lumpur' },
  { id: 41327, name: 'Pulau Pinang' },
  { id: 41336, name: 'Johor' },
  { id: 41330, name: 'Perak' },
  { id: 41332, name: 'Negeri Sembilan' },
  { id: 41324, name: 'Melaka' },
  { id: 41325, name: 'Kedah' },
  { id: 41335, name: 'Pahang' },
  { id: 41361, name: 'Sabah' },
  { id: 41367, name: 'Sarawak' },
];

interface Props {
  tinyModel: TinyLgbModel | null;
}

export const ShelterCoachTab: React.FC<Props> = ({ tinyModel }) => {
  const [petName, setPetName] = useState('Kopiko');
  const [form, setForm] = useState<ShelterIntakeInput>({
    type: 1,
    ageMonths: 24,
    isMixedBreed: 1,
    gender: 1,
    isBlackPrimary: 1,
    maturitySize: 2,
    furLength: 1,
    vaccinated: 2,
    dewormed: 2,
    sterilized: 2,
    health: 1,
    quantity: 1,
    fee: 0,
    stateId: 41326,
    photoAmt: 1,
    hasName: 1,
    descWordCount: 18,
  });

  const [photoAnalysis, setPhotoAnalysis] = useState<VisionAnalysis | null>(null);
  const [photoUrl, setPhotoUrl] = useState<string>('');
  const [copied, setCopied] = useState(false);

  const prediction = useMemo(() => {
    if (!tinyModel) return null;
    return predictShelterLongStayJS(tinyModel, form);
  }, [tinyModel, form]);

  // Counterfactual listing readiness simulation: what happens if shelter adds 4 crisp photos + fuller bio (60 words)
  const improvedPrediction = useMemo(() => {
    if (!tinyModel) return null;
    return predictShelterLongStayJS(tinyModel, {
      ...form,
      photoAmt: Math.max(4, form.photoAmt),
      descWordCount: Math.max(60, form.descWordCount),
      hasName: 1,
    });
  }, [tinyModel, form]);

  const stateName = STATES.find((s) => s.id === form.stateId)?.name || 'Selangor';

  const embedCode = useMemo(() => {
    if (!prediction) return '';
    const topNeed = prediction.medNeeds[0] || { label: 'Food & Care', rm: 50 };
    return buildShelterEmbedSnippet({
      petName,
      species: form.type === 1 ? 'Dog' : 'Cat',
      stateName,
      pLongStay: prediction.pLongStay,
      expectedDays: prediction.expectedDays,
      totalBudgetRm: prediction.totalBudgetRm,
      pawScore: photoAnalysis?.pawpularity ?? 36,
      topNeedLabel: topNeed.label,
      topNeedRm: topNeed.rm,
    });
  }, [prediction, petName, form.type, stateName, photoAnalysis]);

  const handlePhotoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const url = URL.createObjectURL(f);
    setPhotoUrl(url);
    const img = new Image();
    img.onload = async () => {
      const res = await analyzePetImage(img, { checkDuplicate: false, recordHash: false });
      setPhotoAnalysis(res);
    };
    img.src = url;
  };

  const handleCopy = () => {
    navigator.clipboard.writeText(embedCode);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const photoTips = useMemo(() => {
    const tips: string[] = [];
    if (form.photoAmt < 3) tips.push(`Add ${3 - form.photoAmt}+ more photos (dataset observational long-stay rate drops from 32.9% at 1 photo to 25.2% at 4–6 photos).`);
    if (form.descWordCount < 40) tips.push('Expand profile bio to 50+ words mentioning temperament, house-training, and medical status.');
    if (photoAnalysis) {
      if (photoAnalysis.flags.Blur >= 0.12) tips.push('High blur risk detected: retake in daylight or run PawCard Auto-Enhance unsharp pass.');
      if (photoAnalysis.flags.Occlusion >= 0.25) tips.push('Occlusion/cage bars detected: shoot at eye level outside enclosure for higher engagement.');
      if (photoAnalysis.flags.Eyes < 0.65) tips.push('Eye contact weak: hold a treat just above the lens so both eyes catch light.');
      if (photoAnalysis.flags.Info >= 0.12) tips.push('Text overlay detected on photo: remove stickers/text banners from the main thumbnail.');
    }
    if (tips.length === 0) tips.push('Great listing readiness! Ready to embed micro-fundraising widget directly on PetFinder.my.');
    return tips;
  }, [form.photoAmt, form.descWordCount, photoAnalysis]);

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left: 10-Second Shelter Intake Form */}
      <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm lg:col-span-5">
        <div className="inline-flex items-center gap-1.5 rounded-full bg-teal-50 px-3 py-1 text-xs font-semibold text-teal-700">
          Zero-Backend 33.1 KB Pure-JS LightGBM • Free Forever for Shelters
        </div>
        <h2 className="mt-2 text-lg font-bold text-zinc-900">Shelter Intake Triage & Photo Coach</h2>
        <p className="text-xs text-zinc-500">
          Predicts long-stay risk (&gt;100 days unadopted) instantly in-browser using our RescuerID-grouped model (OOF AUC 0.735 tiny-JS / 0.757 full).
        </p>

        <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
          <div>
            <label className="font-semibold text-zinc-700">Pet Name</label>
            <input
              value={petName}
              onChange={(e) => setPetName(e.target.value)}
              className="mt-1 w-full rounded-lg border border-zinc-200 px-2.5 py-1.5"
            />
          </div>
          <div>
            <label className="font-semibold text-zinc-700">Species</label>
            <select
              value={form.type}
              onChange={(e) => setForm({ ...form, type: Number(e.target.value) as 1 | 2 })}
              className="mt-1 w-full rounded-lg border border-zinc-200 px-2.5 py-1.5"
            >
              <option value={1}>Dog</option>
              <option value={2}>Cat</option>
            </select>
          </div>
          <div>
            <label className="font-semibold text-zinc-700">Age (months): {form.ageMonths}m</label>
            <input
              type="range"
              min={1}
              max={120}
              value={form.ageMonths}
              onChange={(e) => setForm({ ...form, ageMonths: Number(e.target.value) })}
              className="mt-2 w-full accent-teal-700"
            />
          </div>
          <div>
            <label className="font-semibold text-zinc-700">State</label>
            <select
              value={form.stateId}
              onChange={(e) => setForm({ ...form, stateId: Number(e.target.value) })}
              className="mt-1 w-full rounded-lg border border-zinc-200 px-2.5 py-1.5"
            >
              {STATES.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="font-semibold text-zinc-700">Photo Count: {form.photoAmt}</label>
            <input
              type="range"
              min={0}
              max={10}
              value={form.photoAmt}
              onChange={(e) => setForm({ ...form, photoAmt: Number(e.target.value) })}
              className="mt-2 w-full accent-orange-500"
            />
          </div>
          <div>
            <label className="font-semibold text-zinc-700">Bio Words: {form.descWordCount}</label>
            <input
              type="range"
              min={0}
              max={150}
              value={form.descWordCount}
              onChange={(e) => setForm({ ...form, descWordCount: Number(e.target.value) })}
              className="mt-2 w-full accent-orange-500"
            />
          </div>
          <div>
            <label className="font-semibold text-zinc-700">Breed Type</label>
            <select
              value={form.isMixedBreed}
              onChange={(e) => setForm({ ...form, isMixedBreed: Number(e.target.value) as 0 | 1 })}
              className="mt-1 w-full rounded-lg border border-zinc-200 px-2.5 py-1.5"
            >
              <option value={1}>Mixed / Local (Kampung/DSH)</option>
              <option value={0}>Purebred</option>
            </select>
          </div>
          <div>
            <label className="font-semibold text-zinc-700">Adoption Fee (RM)</label>
            <input
              type="number"
              min={0}
              max={1000}
              value={form.fee}
              onChange={(e) => setForm({ ...form, fee: Number(e.target.value) })}
              className="mt-1 w-full rounded-lg border border-zinc-200 px-2.5 py-1.5"
            />
          </div>
        </div>

        {/* Medical status toggles */}
        <div className="mt-4 grid grid-cols-3 gap-2 text-xs">
          {(
            [
              ['vaccinated', 'Vaccinated'],
              ['dewormed', 'Dewormed'],
              ['sterilized', 'Sterilized'],
            ] as const
          ).map(([field, label]) => (
            <button
              key={field}
              onClick={() => setForm({ ...form, [field]: form[field] === 1 ? 2 : 1 })}
              className={`rounded-xl border px-2 py-2 font-semibold transition ${
                form[field] === 1
                  ? 'border-emerald-300 bg-emerald-50 text-emerald-800'
                  : 'border-amber-200 bg-amber-50 text-amber-800'
              }`}
            >
              {label}: {form[field] === 1 ? 'Yes' : 'Needed'}
            </button>
          ))}
        </div>

        {/* Optional shelter photo upload */}
        <div className="mt-4 rounded-xl border border-dashed border-zinc-300 bg-zinc-50 p-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-zinc-700">Optional: Check Rescue Photo via ONNX</span>
            <label className="cursor-pointer inline-flex items-center gap-1 rounded-lg bg-zinc-900 px-2.5 py-1 text-xs font-semibold text-white hover:bg-zinc-800">
              <Upload className="h-3 w-3" /> Select Photo
              <input type="file" accept="image/*" onChange={handlePhotoUpload} className="hidden" />
            </label>
          </div>
          {photoUrl && photoAnalysis && (
            <div className="mt-2 flex items-center gap-3">
              <img src={photoUrl} alt="Shelter pet" className="h-14 w-14 rounded-lg object-cover" />
              <div className="text-xs">
                <div className="font-bold text-zinc-900">ONNX Photo Appeal: {photoAnalysis.pawpularity}/100</div>
                <div className="text-zinc-500">
                  Blur {Math.round(photoAnalysis.flags.Blur * 100)}% • Occlusion {Math.round(photoAnalysis.flags.Occlusion * 100)}% • Eyes{' '}
                  {Math.round(photoAnalysis.flags.Eyes * 100)}%
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Right: Risk Output + Actionable Coaching + 1.4KB Embed Generator */}
      <div className="space-y-4 lg:col-span-7">
        {prediction && (
          <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div className="rounded-xl bg-rose-50 p-3.5">
                <div className="text-xs font-semibold text-rose-700">Calibrated Long-Stay Risk</div>
                <div className="mt-1 text-3xl font-black text-rose-900">{Math.round(prediction.pLongStay * 100)}%</div>
                <div className="text-[11px] font-medium text-rose-700">{prediction.riskTier} (&gt;100 days)</div>
              </div>
              <div className="rounded-xl bg-amber-50 p-3.5">
                <div className="text-xs font-semibold text-amber-800">Est. Shelter Care Budget</div>
                <div className="mt-1 text-3xl font-black text-amber-950">RM {prediction.totalBudgetRm}</div>
                <div className="text-[11px] font-medium text-amber-800">~{prediction.expectedDays} expected days + medical</div>
              </div>
              <div className="rounded-xl bg-emerald-50 p-3.5">
                <div className="text-xs font-semibold text-emerald-800">With 4+ Photos & Full Bio</div>
                <div className="mt-1 text-3xl font-black text-emerald-950">
                  {improvedPrediction ? `${Math.round(improvedPrediction.pLongStay * 100)}%` : '—'}
                </div>
                <div className="text-[11px] font-medium text-emerald-700">
                  {improvedPrediction
                    ? `${Math.round((improvedPrediction.pLongStay - prediction.pLongStay) * 100)}% risk shift (associational)`
                    : ''}
                </div>
              </div>
            </div>

            <div className="mt-4">
              <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-zinc-600">
                <Sparkles className="h-3.5 w-3.5 text-orange-500" /> Actionable Photo & Listing Coach
              </div>
              <ul className="mt-2 space-y-1.5 text-xs text-zinc-700">
                {photoTips.map((t, i) => (
                  <li key={i} className="flex items-start gap-2 rounded-lg bg-zinc-50 px-3 py-2">
                    <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-orange-500" />
                    <span>{t}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        )}

        {/* Embeddable Micro-Widget Preview & Copy */}
        <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="flex items-center gap-1.5 text-sm font-bold text-zinc-900">
                <Code2 className="h-4 w-4 text-teal-700" /> 1.4 KB Zero-Server PetFinder.my Embed Widget
              </h3>
              <p className="text-xs text-zinc-500">Drop directly into any shelter page or CMS. No backend, no API keys, no recurring bills.</p>
            </div>
            <button
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 rounded-xl bg-zinc-900 px-3 py-2 text-xs font-bold text-white hover:bg-zinc-800"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
              {copied ? 'Copied HTML!' : 'Copy Snippet'}
            </button>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="flex items-center justify-center rounded-xl bg-zinc-100 p-4">
              <div dangerouslySetInnerHTML={{ __html: embedCode }} />
            </div>
            <pre className="max-h-60 overflow-auto rounded-xl bg-zinc-950 p-3 text-[11px] leading-relaxed text-emerald-300">
              {embedCode}
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
};
