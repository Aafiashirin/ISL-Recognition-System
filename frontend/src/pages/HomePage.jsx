import React from 'react';
import {
  Camera,
  BookOpen,
  Volume2,
  ShieldCheck,
  Hand,
  ArrowRight,
  Cpu,
  Languages,
  Activity,
} from 'lucide-react';
import { StatusBadge } from '../components/StatusBadge';

export function HomePage({ onNavigate, modelInfo, apiHealthy }) {
  const staticReady = modelInfo?.static?.loaded;
  const dynamicReady = modelInfo?.dynamic?.loaded;
  const staticCount = modelInfo?.static?.classes?.length || 0;
  const dynamicCount = modelInfo?.dynamic?.classes?.length || 0;
  const staticAcc = modelInfo?.static?.metrics?.test_accuracy;
  const dynamicAcc = modelInfo?.dynamic?.metrics?.test_accuracy;

  const features = [
    {
      icon: Hand,
      title: 'Two-Hand MediaPipe Tracking',
      desc: 'Tracks up to two hands simultaneously with scale- and translation-invariant 128-dim landmark normalization — essential for Indian Sign Language.',
    },
    {
      icon: Cpu,
      title: 'Trained Deep Learning Models',
      desc: 'Powered by real TensorFlow/Keras models trained on verified public ISL datasets: a regularized MLP for A–Z and a Conv1D-BiGRU for dynamic emergency signs.',
    },
    {
      icon: ShieldCheck,
      title: 'Stable Predictions & Thresholding',
      desc: 'Uses multi-frame probability smoothing and configurable confidence thresholds, showing UNKNOWN / SIGN NOT RECOGNISED when confidence is low.',
    },
    {
      icon: Languages,
      title: 'Multilingual Text & Speech',
      desc: 'Instant browser Text-to-Speech output in English, Hindi, Kannada, and Malayalam with one-click repeat and sentence builder.',
    },
    {
      icon: BookOpen,
      title: 'Verified Gesture Library',
      desc: 'Browse authentic ISL reference images populated directly from the downloaded datasets, searchable and mapped directly to trained model classes.',
    },
    {
      icon: Activity,
      title: 'Live System Diagnostics',
      desc: 'Transparent status dashboard verifying camera permission, MediaPipe readiness, loaded model weights, API health, and dataset statistics.',
    },
  ];

  return (
    <div className="space-y-10">
      {/* Hero Section */}
      <section className="relative overflow-hidden rounded-3xl border border-sky-100 bg-gradient-to-br from-white via-sky-50 to-sky-100/70 p-8 shadow-sm sm:p-12">
        <div className="grid items-center gap-8 lg:grid-cols-12">
          <div className="lg:col-span-7 space-y-5">
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge status={apiHealthy ? 'ok' : 'warn'} label={apiHealthy ? 'Backend API Live' : 'Connecting to API...'} />
              {staticReady && <StatusBadge status="info" label={`A–Z Model Ready (${staticCount} classes)`} />}
              {dynamicReady && <StatusBadge status="info" label={`Emergency Model Ready (${dynamicCount} classes)`} />}
            </div>

            <h1 className="text-4xl font-extrabold tracking-tight text-slate-900 sm:text-5xl">
              Real-Time <span className="text-sky-600">Indian Sign Language</span> Recognition System
            </h1>

            <p className="max-w-2xl text-base leading-relaxed text-slate-600 sm:text-lg">
              An accessible, AI-powered web application that translates Indian Sign Language
              alphabet fingerspelling and emergency communication gestures into text and
              multilingual speech directly from your webcam.
            </p>

            <div className="flex flex-wrap gap-3 pt-2">
              <button
                onClick={() => onNavigate('live')}
                className="btn-primary px-6 py-3.5 text-base shadow-md shadow-sky-200"
              >
                <Camera className="h-5 w-5" />
                Start Recognition
                <ArrowRight className="h-4 w-4" />
              </button>
              <button
                onClick={() => onNavigate('library')}
                className="btn-secondary px-6 py-3.5 text-base"
              >
                <BookOpen className="h-5 w-5" />
                Explore Gesture Library
              </button>
            </div>
          </div>

          <div className="lg:col-span-5">
            <div className="rounded-2xl border border-sky-200/70 bg-white/90 p-6 shadow-md backdrop-blur space-y-4">
              <div className="flex items-center gap-3">
                <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-sky-100 text-sky-700">
                  <Volume2 className="h-5 w-5" />
                </div>
                <div>
                  <h2 className="text-sm font-bold text-slate-900">Live Model Summary</h2>
                  <p className="text-xs text-slate-500">Loaded from verified local artifacts</p>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-xl bg-sky-50/80 p-3.5 border border-sky-100">
                  <div className="text-xs font-medium text-slate-500">Alphabet Classes</div>
                  <div className="mt-1 text-2xl font-bold text-sky-700">{staticCount || '—'}</div>
                  <div className="mt-0.5 text-[11px] text-slate-500">
                    {staticAcc ? `Test Acc: ${(staticAcc * 100).toFixed(1)}%` : 'Training status'}
                  </div>
                </div>
                <div className="rounded-xl bg-sky-50/80 p-3.5 border border-sky-100">
                  <div className="text-xs font-medium text-slate-500">Emergency Words</div>
                  <div className="mt-1 text-2xl font-bold text-sky-700">{dynamicCount || '—'}</div>
                  <div className="mt-0.5 text-[11px] text-slate-500">
                    {dynamicAcc ? `Test Acc: ${(dynamicAcc * 100).toFixed(1)}%` : 'Dynamic video model'}
                  </div>
                </div>
                <div className="rounded-xl bg-slate-50 p-3.5 border border-slate-100">
                  <div className="text-xs font-medium text-slate-500">Hand Tracking</div>
                  <div className="mt-1 text-lg font-bold text-slate-800">2 Hands</div>
                  <div className="mt-0.5 text-[11px] text-slate-500">MediaPipe 21×2 pts</div>
                </div>
                <div className="rounded-xl bg-slate-50 p-3.5 border border-slate-100">
                  <div className="text-xs font-medium text-slate-500">Speech Output</div>
                  <div className="mt-1 text-lg font-bold text-slate-800">4 Languages</div>
                  <div className="mt-0.5 text-[11px] text-slate-500">EN • HI • KN • ML</div>
                </div>
              </div>

              <button
                onClick={() => onNavigate('diagnostics')}
                className="w-full rounded-xl border border-sky-200 bg-sky-50 py-2 text-xs font-semibold text-sky-700 transition hover:bg-sky-100"
              >
                Run System Diagnostics →
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Feature Grid */}
      <section className="space-y-4">
        <div className="flex items-end justify-between">
          <div>
            <h2 className="text-2xl font-bold text-slate-900">Key Capabilities</h2>
            <p className="text-sm text-slate-500">
              End-to-end computer vision, deep learning, and accessible web engineering
            </p>
          </div>
        </div>

        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {features.map(({ icon: Icon, title, desc }) => (
            <div key={title} className="card-surface p-6 transition hover:border-sky-300 hover:shadow-md">
              <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-xl bg-sky-100 text-sky-700">
                <Icon className="h-5 w-5" />
              </div>
              <h3 className="text-base font-bold text-slate-900">{title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-600">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Quick Flow */}
      <section className="card-surface p-6 sm:p-8">
        <h2 className="text-lg font-bold text-slate-900 mb-5">How Live Recognition Works</h2>
        <div className="grid gap-4 sm:grid-cols-4">
          {[
            ['1', 'Allow Camera', 'Click Start Recognition and grant browser webcam permission.'],
            ['2', 'Show Your Sign', 'Place one or both hands clearly in view under good lighting.'],
            ['3', 'AI Prediction', 'MediaPipe extracts landmarks and the trained model predicts the sign.'],
            ['4', 'Text & Audio', 'Stable results appear immediately with confidence and speech output.'],
          ].map(([num, title, text]) => (
            <div key={num} className="flex items-start gap-3">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-sky-600 text-sm font-bold text-white">
                {num}
              </div>
              <div>
                <h3 className="text-sm font-bold text-slate-900">{title}</h3>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">{text}</p>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
