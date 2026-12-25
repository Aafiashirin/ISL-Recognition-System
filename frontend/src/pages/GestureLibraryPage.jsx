import React, { useEffect, useMemo, useState } from 'react';
import { Search, CheckCircle2, Info, Volume2, Loader2, AlertCircle } from 'lucide-react';
import { api } from '../api';
import { GestureModal } from '../components/GestureModal';
import { speakText } from '../utils/speech';

export function GestureLibraryPage({ onPractice }) {
  const [gestures, setGestures] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('All');
  const [selected, setSelected] = useState(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    api
      .library()
      .then((data) => {
        if (!active) return;
        setGestures(data.gestures || []);
        setError('');
      })
      .catch((err) => {
        if (!active) return;
        setError(err.message || 'Unable to load gesture library.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const categories = useMemo(() => {
    const cats = Array.from(new Set(gestures.map((g) => g.category)));
    return ['All', ...cats.sort()];
  }, [gestures]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return gestures.filter((g) => {
      const catOk = category === 'All' || g.category === category;
      if (!catOk) return false;
      if (!q) return true;
      return (
        g.display_name.toLowerCase().includes(q) ||
        g.label.toLowerCase().includes(q) ||
        (g.meaning || '').toLowerCase().includes(q) ||
        (g.explanation || '').toLowerCase().includes(q)
      );
    });
  }, [gestures, query, category]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 sm:text-3xl">Gesture Library</h1>
          <p className="text-sm text-slate-500">
            Authentic Indian Sign Language reference images populated directly from downloaded, labelled datasets.
          </p>
        </div>

        <div className="text-sm font-semibold text-sky-700">
          {filtered.length} gesture{filtered.length === 1 ? '' : 's'} shown
        </div>
      </div>

      {/* Search & Category Filter */}
      <div className="card-surface flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="relative flex-1 max-w-md">
          <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search letters or words (e.g., A, Doctor, Help)..."
            className="w-full rounded-xl border border-sky-200 bg-sky-50/40 py-2.5 pl-9 pr-4 text-sm text-slate-800 placeholder:text-slate-400 focus:border-sky-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-sky-200"
          />
        </div>

        <div className="flex flex-wrap gap-2">
          {categories.map((cat) => (
            <button
              key={cat}
              onClick={() => setCategory(cat)}
              className={`rounded-xl px-4 py-2 text-sm font-semibold transition ${
                category === cat
                  ? 'bg-sky-600 text-white shadow-sm'
                  : 'bg-sky-50 text-sky-800 hover:bg-sky-100'
              }`}
            >
              {cat}
            </button>
          ))}
        </div>
      </div>

      {/* States */}
      {loading && (
        <div className="card-surface flex items-center justify-center gap-3 p-12 text-slate-600">
          <Loader2 className="h-5 w-5 animate-spin text-sky-600" />
          Loading verified gesture library...
        </div>
      )}

      {!loading && error && (
        <div className="flex items-center gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-700">
          <AlertCircle className="h-5 w-5 shrink-0" />
          {error}
        </div>
      )}

      {!loading && !error && filtered.length === 0 && (
        <div className="card-surface p-12 text-center text-slate-500">
          No gestures match your search criteria. Try clearing the search filter.
        </div>
      )}

      {/* Cards Grid */}
      {!loading && !error && filtered.length > 0 && (
        <div className="grid gap-5 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
          {filtered.map((g) => (
            <article
              key={`${g.category}-${g.label}`}
              onClick={() => setSelected(g)}
              className="card-surface group cursor-pointer overflow-hidden transition hover:-translate-y-0.5 hover:border-sky-300 hover:shadow-md flex flex-col"
            >
              <div className="relative flex aspect-square items-center justify-center bg-sky-50/70 p-3 overflow-hidden">
                <img
                  src={g.image_url}
                  alt={g.display_name}
                  loading="lazy"
                  className="h-full w-full rounded-xl object-contain bg-white p-1 transition duration-200 group-hover:scale-105"
                />
                <span className="absolute left-3 top-3 rounded-full bg-white/95 px-2.5 py-0.5 text-[11px] font-semibold text-sky-800 shadow-sm border border-sky-100">
                  {g.category}
                </span>
              </div>

              <div className="flex flex-1 flex-col justify-between p-4">
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <h3 className="text-lg font-bold text-slate-900">{g.display_name}</h3>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        speakText(g.translations?.en || g.display_name, 'en');
                      }}
                      className="rounded-lg p-1.5 text-sky-600 hover:bg-sky-100"
                      title="Speak gesture name"
                    >
                      <Volume2 className="h-4 w-4" />
                    </button>
                  </div>
                  <p className="mt-0.5 text-xs font-medium text-sky-700 line-clamp-1">
                    {g.meaning}
                  </p>
                  <p className="mt-2 text-xs text-slate-500 line-clamp-2">
                    {g.explanation}
                  </p>
                </div>

                <div className="mt-3 pt-3 border-t border-slate-100 flex items-center justify-between">
                  {g.live_supported ? (
                    <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-emerald-700">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      Recognised Live
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-amber-700">
                      <Info className="h-3.5 w-3.5" />
                      Reference Only
                    </span>
                  )}
                  <span className="text-[11px] font-medium text-sky-600 group-hover:underline">
                    View details →
                  </span>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}

      <GestureModal
        gesture={selected}
        onClose={() => setSelected(null)}
        onPractice={onPractice}
      />
    </div>
  );
}
