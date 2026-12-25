import React from 'react';
import { X, Volume2, CheckCircle2, Info, Camera } from 'lucide-react';
import { speakText } from '../utils/speech';

export function GestureModal({ gesture, onClose, onPractice }) {
  if (!gesture) return null;
  const translations = gesture.translations || {};

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="relative w-full max-w-2xl overflow-hidden rounded-3xl bg-white shadow-2xl border border-sky-100"
        onClick={(e) => e.stopPropagation()}
      >
        <button
          onClick={onClose}
          className="absolute right-4 top-4 z-10 rounded-full bg-white/90 p-2 text-slate-600 shadow hover:bg-sky-50 hover:text-slate-900"
          aria-label="Close details"
        >
          <X className="h-5 w-5" />
        </button>

        <div className="grid sm:grid-cols-2">
          <div className="flex items-center justify-center bg-sky-50 p-6">
            <img
              src={gesture.image_url}
              alt={gesture.display_name}
              className="max-h-80 w-full rounded-2xl object-contain bg-white p-2 shadow-sm"
            />
          </div>

          <div className="flex flex-col justify-between p-6">
            <div>
              <div className="flex flex-wrap items-center gap-2 mb-3">
                <span className="rounded-full bg-sky-100 px-3 py-1 text-xs font-semibold text-sky-800">
                  {gesture.category}
                </span>
                <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700 capitalize">
                  {gesture.gesture_type} gesture
                </span>
                {gesture.live_supported ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 text-xs font-semibold text-emerald-700">
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Live Model Ready
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 border border-amber-200 px-2.5 py-0.5 text-xs font-semibold text-amber-700">
                    <Info className="h-3.5 w-3.5" />
                    Library Reference Only
                  </span>
                )}
              </div>

              <h2 className="text-3xl font-bold text-slate-900">
                {gesture.display_name}
              </h2>
              <p className="mt-1 text-sm font-medium text-sky-700">
                {gesture.meaning}
              </p>

              <p className="mt-4 text-sm leading-relaxed text-slate-600">
                {gesture.explanation}
              </p>

              <div className="mt-4 rounded-xl bg-slate-50 p-3 border border-slate-100">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                  Multilingual Output
                </div>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  {Object.entries(translations).map(([code, val]) => (
                    <button
                      key={code}
                      onClick={() => speakText(val, code)}
                      className="flex items-center justify-between rounded-lg bg-white px-2.5 py-1.5 border border-slate-200 hover:border-sky-300 hover:bg-sky-50 text-left transition"
                    >
                      <span className="truncate font-medium text-slate-800">{val}</span>
                      <span className="ml-1 uppercase text-[10px] text-sky-600 font-bold">{code}</span>
                    </button>
                  ))}
                </div>
              </div>

              <p className="mt-3 text-[11px] text-slate-400">
                Source: {gesture.source_dataset}
              </p>
            </div>

            <div className="mt-5 flex flex-wrap gap-2">
              <button
                onClick={() => speakText(translations.en || gesture.display_name, 'en')}
                className="btn-secondary flex-1"
              >
                <Volume2 className="h-4 w-4" />
                Speak
              </button>
              {gesture.live_supported && onPractice && (
                <button
                  onClick={() => {
                    onClose();
                    onPractice(gesture.model_mode || 'alphabet');
                  }}
                  className="btn-primary flex-1"
                >
                  <Camera className="h-4 w-4" />
                  Try Live
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
