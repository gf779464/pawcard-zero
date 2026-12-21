import React, { useEffect, useState } from 'react';
import { BarChart3, Building2, Cpu, HeartHandshake, Sparkles } from 'lucide-react';
import {
  getOnnxSession,
  loadShelterCatalog,
  loadTinyLgbModel,
  ShelterPet,
  TinyLgbModel,
} from './lib/mlEngine';
import { OwnerStudioTab } from './components/OwnerStudioTab';
import { ShelterCoachTab } from './components/ShelterCoachTab';
import { ScienceBundle, ScienceLabTab } from './components/ScienceLabTab';

type TabId = 'studio' | 'shelter' | 'science';

const SAMPLE_PHOTOS = [
  { id: 'sample1', label: 'Twin Kittens', src: './samples/sample_1.jpg', defaultName: 'Mochi' },
  { id: 'sample2', label: 'Close-Up Buddy', src: './samples/sample_2.jpg', defaultName: 'Kopi' },
  { id: 'sample3', label: 'Blurry Rescue', src: './samples/sample_3.jpg', defaultName: 'Biscuit' },
  { id: 'sample4', label: 'Portrait Friend', src: './samples/sample_4.jpg', defaultName: 'Pandan' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('studio');
  const [modelStatus, setModelStatus] = useState('Initializing on-device ONNX Runtime...');
  const [shelterPets, setShelterPets] = useState<ShelterPet[]>([]);
  const [tinyModel, setTinyModel] = useState<TinyLgbModel | null>(null);
  const [scienceBundle, setScienceBundle] = useState<ScienceBundle | null>(null);

  useEffect(() => {
    getOnnxSession(setModelStatus).catch((e) => setModelStatus(`Model init warning: ${e.message}`));
    loadShelterCatalog()
      .then((c) => setShelterPets(c.pets))
      .catch(() => {});
    loadTinyLgbModel()
      .then(setTinyModel)
      .catch(() => {});
    fetch('./models/science_bundle.json')
      .then((r) => (r.ok ? r.json() : null))
      .then(setScienceBundle)
      .catch(() => {});
  }, []);

  return (
    <div className="min-h-screen bg-[#faf8f5] text-zinc-900">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 border-b border-zinc-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-orange-500 to-teal-700 text-white shadow-sm">
              <HeartHandshake className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-black tracking-tight text-zinc-900">PawCard Zero</h1>
                <span className="rounded-full bg-teal-50 px-2 py-0.5 text-[10px] font-bold text-teal-800">
                  $0/MO SERVERLESS ONNX
                </span>
              </div>
              <p className="text-xs text-zinc-500">PetFinder.my AI Fur Good • Client-Side AI Pet Studio & Rescue Matcher</p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="hidden items-center gap-1.5 rounded-full border border-zinc-200 bg-zinc-50 px-3 py-1 text-[11px] font-medium text-zinc-600 md:inline-flex">
              <Cpu className="h-3.5 w-3.5 text-teal-600" /> {modelStatus}
            </span>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="mx-auto flex max-w-7xl gap-1 overflow-x-auto px-4 sm:px-6">
          {[
            { id: 'studio', label: 'Pet Owner Studio ($2.50 Micro-Tip)', icon: Sparkles },
            { id: 'shelter', label: 'Shelter Photo Coach & 1.4KB Embed', icon: Building2 },
            { id: 'science', label: 'Validation, Anti-Abuse & $0 Economics', icon: BarChart3 },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id as TabId)}
                className={`inline-flex shrink-0 items-center gap-2 border-b-2 px-4 py-2.5 text-xs font-bold transition ${
                  active
                    ? 'border-orange-500 text-orange-600'
                    : 'border-transparent text-zinc-500 hover:border-zinc-300 hover:text-zinc-800'
                }`}
              >
                <Icon className="h-4 w-4" /> {tab.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {activeTab === 'studio' && <OwnerStudioTab shelterPets={shelterPets} samplePhotos={SAMPLE_PHOTOS} />}
        {activeTab === 'shelter' && <ShelterCoachTab tinyModel={tinyModel} />}
        {activeTab === 'science' && <ScienceLabTab bundle={scienceBundle} />}
      </main>

      {/* Footer */}
      <footer className="mt-10 border-t border-zinc-200 bg-white py-5 text-center text-xs text-zinc-500">
        <div className="mx-auto max-w-7xl px-4">
          <strong>PawCard Zero</strong> — Open-source submission for Kaggle{' '}
          <span className="font-semibold text-zinc-700">PetFinder.my: AI Fur Good</span>. Trained strictly on official starter datasets (zero live site scraping). All checkout flows are transparent sandbox demonstrations.
        </div>
      </footer>
    </div>
  );
}
