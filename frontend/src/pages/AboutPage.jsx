import React from 'react';
import { Database, Cpu, AlertTriangle, Code2, Award } from 'lucide-react';

export function AboutPage({ modelInfo }) {
  const staticM = modelInfo?.static?.metrics || {};
  const dynamicM = modelInfo?.dynamic?.metrics || {};

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900 sm:text-3xl">About Project</h1>
        <p className="text-sm text-slate-500">
          Architecture, verified datasets, real training metrics, and system limitations
        </p>
      </div>

      <section className="card-surface p-6 space-y-3">
        <h2 className="text-lg font-bold text-slate-900">Project Overview</h2>
        <p className="text-sm leading-relaxed text-slate-600">
          This Real-Time Indian Sign Language (ISL) Recognition System bridges the communication gap
          between sign language users and non-signers using computer vision and deep learning.
          Unlike single-handed ASL recognizers, Indian Sign Language heavily relies on <strong>two-handed
          gestures</strong> for fingerspelling and everyday communication. Our pipeline uses MediaPipe
          Hands to track up to two hands simultaneously, normalizes coordinates relative to wrist
          geometry for distance and position invariance, and classifies both static A–Z alphabets and
          dynamic emergency communication words in real time with multilingual speech output.
        </p>
      </section>

      {/* Real Model Performance Cards */}
      <div className="grid gap-6 md:grid-cols-2">
        <section className="card-surface p-6 space-y-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-100 text-sky-700">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-bold text-slate-900">Static A–Z Alphabet Model</h2>
              <p className="text-xs text-slate-500">{staticM.architecture || 'TensorFlow/Keras MLP'}</p>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3 text-center">
            <div className="rounded-xl bg-sky-50 p-3 border border-sky-100">
              <div className="text-[11px] font-medium text-slate-500">Test Accuracy</div>
              <div className="mt-1 text-xl font-bold text-sky-700">
                {staticM.test_accuracy ? `${(staticM.test_accuracy * 100).toFixed(1)}%` : '—'}
              </div>
            </div>
            <div className="rounded-xl bg-sky-50 p-3 border border-sky-100">
              <div className="text-[11px] font-medium text-slate-500">Macro F1</div>
              <div className="mt-1 text-xl font-bold text-sky-700">
                {staticM.test_macro_f1 ? `${(staticM.test_macro_f1 * 100).toFixed(1)}%` : '—'}
              </div>
            </div>
            <div className="rounded-xl bg-sky-50 p-3 border border-sky-100">
              <div className="text-[11px] font-medium text-slate-500">Classes</div>
              <div className="mt-1 text-xl font-bold text-sky-700">
                {staticM.num_classes || '—'}
              </div>
            </div>
          </div>

          <ul className="text-xs text-slate-600 space-y-1.5 list-disc pl-4">
            <li>Features: {staticM.feature_type || '128-dim canonical 2-hand normalized landmarks'}</li>
            <li>Samples (raw train / val / test): {staticM.train_samples_raw || 0} / {staticM.val_samples || 0} / {staticM.test_samples || 0}</li>
            <li>Augmentation: Horizontal mirroring + landmark Gaussian jitter (training split only)</li>
          </ul>
        </section>

        <section className="card-surface p-6 space-y-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-100 text-sky-700">
              <Award className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-bold text-slate-900">Dynamic Emergency Words Model</h2>
              <p className="text-xs text-slate-500">{dynamicM.architecture || 'Conv1D + BiGRU Sequence Model'}</p>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3 text-center">
            <div className="rounded-xl bg-sky-50 p-3 border border-sky-100">
              <div className="text-[11px] font-medium text-slate-500">Test Accuracy</div>
              <div className="mt-1 text-xl font-bold text-sky-700">
                {dynamicM.test_accuracy ? `${(dynamicM.test_accuracy * 100).toFixed(1)}%` : '—'}
              </div>
            </div>
            <div className="rounded-xl bg-sky-50 p-3 border border-sky-100">
              <div className="text-[11px] font-medium text-slate-500">Macro F1</div>
              <div className="mt-1 text-xl font-bold text-sky-700">
                {dynamicM.test_macro_f1 ? `${(dynamicM.test_macro_f1 * 100).toFixed(1)}%` : '—'}
              </div>
            </div>
            <div className="rounded-xl bg-sky-50 p-3 border border-sky-100">
              <div className="text-[11px] font-medium text-slate-500">Classes</div>
              <div className="mt-1 text-xl font-bold text-sky-700">
                {dynamicM.num_classes || '—'}
              </div>
            </div>
          </div>

          <ul className="text-xs text-slate-600 space-y-1.5 list-disc pl-4">
            <li>Features: {dynamicM.feature_type || '30-frame 2-hand landmark + velocity sequences'}</li>
            <li>Videos (raw train / val / test): {dynamicM.train_samples_raw || 0} / {dynamicM.val_samples || 0} / {dynamicM.test_samples || 0}</li>
            <li>Supported words: {(dynamicM.classes || []).join(', ') || 'Not trained yet'}</li>
          </ul>
        </section>
      </div>

      {/* Dataset Sources */}
      <section className="card-surface p-6 space-y-4">
        <div className="flex items-center gap-2.5">
          <Database className="h-5 w-5 text-sky-600" />
          <h2 className="text-lg font-bold text-slate-900">Dataset Sources &amp; Attribution</h2>
        </div>

        <div className="grid gap-3 text-sm">
          <div className="rounded-xl border border-emerald-100 bg-emerald-50/40 p-4">
            <div className="font-bold text-slate-900">1. RealSign ISL Alphabet Dataset (CC0-1.0 Public Domain)</div>
            <div className="text-xs text-slate-600 mt-1">
              26 ISL alphabet classes (A–Z) contributed by 4 diverse signers with varied lighting and backgrounds, plus reference Letters/ images for the Gesture Library.
            </div>
            <a
              href="https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset"
              target="_blank"
              rel="noreferrer"
              className="mt-1 inline-block text-xs font-semibold text-sky-700 hover:underline"
            >
              github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset
            </a>
          </div>

          <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-4">
            <div className="font-bold text-slate-900">2. Emergency ISL Hand Gesture Video Dataset (CC BY 4.0)</div>
            <div className="text-xs text-slate-600 mt-1">
              Authors: Adithya V. &amp; Rajesh R. • DOI: <code>10.17632/2vfdm42337.1</code> • Cropped video sequences of 8 emergency words (accident, call, doctor, help, hot, lose, pain, thief) from 26 participants.
            </div>
            <a
              href="https://data.mendeley.com/datasets/2vfdm42337/1"
              target="_blank"
              rel="noreferrer"
              className="mt-1 inline-block text-xs font-semibold text-sky-700 hover:underline"
            >
              data.mendeley.com/datasets/2vfdm42337/1
            </a>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <div className="font-bold text-slate-800">3. Sign Dictionary ISL Words Video — Intentionally Skipped</div>
            <div className="text-xs text-slate-600 mt-1">
              HuggingFace repository <code>suneetpaul/sign-dictionary-isl-words-video</code> (CC BY-SA 4.0) totals ~7.1 GB across 7 WebDataset shards with only ~1 video per gloss (3,077 glosses), which is insufficient samples per class for supervised sequence classification and unnecessarily large for local demonstration.
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <div className="font-bold text-slate-800">4. Ayesha Hannure ISL Alphabet Dataset — Optional Supplement</div>
            <div className="text-xs text-slate-600 mt-1">
              Available via <code>--include-ayesha</code> in <code>scripts/download_datasets.py</code> (Apache-2.0). Not required by default since RealSign provides multi-signer RGB images across all 26 classes.
            </div>
          </div>
        </div>
      </section>

      {/* Tech Stack */}
      <section className="card-surface p-6 space-y-3">
        <div className="flex items-center gap-2.5">
          <Code2 className="h-5 w-5 text-sky-600" />
          <h2 className="text-lg font-bold text-slate-900">Technology Stack</h2>
        </div>
        <div className="flex flex-wrap gap-2">
          {[
            'Python 3.10',
            'TensorFlow / Keras',
            'MediaPipe Hands',
            'OpenCV',
            'scikit-learn',
            'FastAPI',
            'Uvicorn',
            'React 18',
            'Vite',
            'Tailwind CSS',
            'Web Speech API (TTS)',
          ].map((tech) => (
            <span
              key={tech}
              className="rounded-xl border border-sky-200 bg-sky-50 px-3 py-1.5 text-xs font-semibold text-sky-800"
            >
              {tech}
            </span>
          ))}
        </div>
      </section>

      {/* Limitations */}
      <section className="rounded-2xl border border-amber-200 bg-amber-50/60 p-6 space-y-2">
        <div className="flex items-center gap-2 text-amber-800 font-bold text-base">
          <AlertTriangle className="h-5 w-5" />
          Honest Limitations
        </div>
        <ul className="list-disc pl-5 text-xs leading-relaxed text-amber-900/90 space-y-1">
          <li>Common everyday words outside the 8 emergency signs (e.g., HELLO, SORRY, THANK YOU, PLEASE, WATER, FOOD) are not included in the live classifier because multi-sample labelled public video datasets for them were not downloaded without large/gated archives.</li>
          <li>Extreme backlighting, rapid motion blur, or partial occlusion of either hand can reduce MediaPipe landmark accuracy.</li>
          <li>Regional Indian Sign Language dialects may vary slightly in hand shape compared to the RealSign / Mendeley signers.</li>
          <li>Multilingual audio output depends on which TTS voices (English, Hindi, Kannada, Malayalam) are installed in your browser/operating system.</li>
        </ul>
      </section>
    </div>
  );
}
