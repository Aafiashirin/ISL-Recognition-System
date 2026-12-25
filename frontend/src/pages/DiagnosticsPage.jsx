import React, { useEffect, useState } from 'react';
import { RefreshCw, Camera, CheckCircle2, XCircle, Cpu, Database, Server, Hand } from 'lucide-react';
import { api } from '../api';

function CheckCard({ icon: Icon, title, ok, detail, extra }) {
  return (
    <div className="card-surface p-5 flex items-start gap-4">
      <div
        className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl ${
          ok ? 'bg-emerald-100 text-emerald-700' : 'bg-rose-100 text-rose-700'
        }`}
      >
        <Icon className="h-5 w-5" />
      </div>
      <div className="flex-1 min-w-0">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-slate-900">{title}</h3>
          {ok ? (
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 text-xs font-semibold text-emerald-700">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Working
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 border border-rose-200 px-2.5 py-0.5 text-xs font-semibold text-rose-700">
              <XCircle className="h-3.5 w-3.5" />
              Issue
            </span>
          )}
        </div>
        <p className="mt-1 text-xs text-slate-600">{detail}</p>
        {extra && <div className="mt-2 text-[11px] font-medium text-sky-700">{extra}</div>}
      </div>
    </div>
  );
}

export function DiagnosticsPage() {
  const [diag, setDiag] = useState(null);
  const [loading, setLoading] = useState(true);
  const [apiErr, setApiErr] = useState('');
  const [latency, setLatency] = useState(null);
  const [cameraStatus, setCameraStatus] = useState({ tested: false, ok: false, message: 'Click Test Camera to check webcam access.' });

  const runChecks = async () => {
    setLoading(true);
    setApiErr('');
    const t0 = performance.now();
    try {
      const data = await api.diagnostics();
      setLatency(Math.round(performance.now() - t0));
      setDiag(data);
    } catch (err) {
      setApiErr(err.message || 'Recognition API is not responding.');
      setDiag(null);
    } finally {
      setLoading(false);
    }
  };

  const testCamera = async () => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraStatus({ tested: true, ok: false, message: 'Webcam API unavailable in this browser.' });
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      const track = stream.getVideoTracks()[0];
      const label = track?.label || 'Default Webcam';
      stream.getTracks().forEach((t) => t.stop());
      setCameraStatus({ tested: true, ok: true, message: `Camera connected: ${label}` });
    } catch (err) {
      setCameraStatus({ tested: true, ok: false, message: `Camera error: ${err.message || err.name}` });
    }
  };

  useEffect(() => {
    runChecks();
  }, []);

  const staticOk = Boolean(diag?.models?.static?.loaded);
  const dynamicOk = Boolean(diag?.models?.dynamic?.loaded);
  const mpOk = diag?.mediapipe?.status === 'ok';
  const dsOk = Boolean(diag?.dataset?.available);
  const staticAcc = diag?.models?.static?.metrics?.test_accuracy;
  const dynamicAcc = diag?.models?.dynamic?.metrics?.test_accuracy;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 sm:text-3xl">System Diagnostics</h1>
          <p className="text-sm text-slate-500">
            Live verification of camera, MediaPipe, trained AI models, API connectivity, and dataset availability
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button onClick={testCamera} className="btn-secondary">
            <Camera className="h-4 w-4" />
            Test Camera
          </button>
          <button onClick={runChecks} disabled={loading} className="btn-primary">
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            Refresh Checks
          </button>
        </div>
      </div>

      {apiErr && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
          Could not reach backend API: {apiErr}
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-2">
        <CheckCard
          icon={Server}
          title="Recognition API"
          ok={Boolean(diag?.api?.status === 'ok')}
          detail={diag?.api?.message || apiErr || 'Checking API health...'}
          extra={latency != null ? `Round-trip latency: ${latency} ms` : null}
        />

        <CheckCard
          icon={Camera}
          title="Webcam Connection"
          ok={cameraStatus.ok}
          detail={cameraStatus.message}
          extra={!cameraStatus.tested ? 'Requires browser camera permission on test.' : null}
        />

        <CheckCard
          icon={Hand}
          title="MediaPipe Hands"
          ok={mpOk}
          detail={diag?.mediapipe?.message || 'Waiting for API...'}
          extra="Configured for up to 2 simultaneous hands"
        />

        <CheckCard
          icon={Cpu}
          title="Static Alphabet Model (A–Z)"
          ok={staticOk}
          detail={
            staticOk
              ? `Loaded (${diag.models.static.backend}) with ${diag.models.static.num_classes} classes.`
              : 'Static trained model is not loaded.'
          }
          extra={staticAcc ? `Held-out test accuracy: ${(staticAcc * 100).toFixed(2)}%` : null}
        />

        <CheckCard
          icon={Cpu}
          title="Dynamic Emergency Words Model"
          ok={dynamicOk}
          detail={
            dynamicOk
              ? `Loaded (${diag.models.dynamic.backend}) with ${diag.models.dynamic.num_classes} emergency classes (${diag.models.dynamic.sequence_length}-frame buffer).`
              : 'Dynamic emergency model is not loaded.'
          }
          extra={dynamicAcc ? `Held-out test accuracy: ${(dynamicAcc * 100).toFixed(2)}%` : null}
        />

        <CheckCard
          icon={Database}
          title="Datasets & Gesture Library"
          ok={dsOk}
          detail={
            dsOk
              ? `Static valid samples: ${diag.dataset.static?.total_valid_samples || 0} • Dynamic sequences: ${diag.dataset.dynamic?.total_valid_sequences || 0}`
              : 'Dataset statistics file not found.'
          }
          extra={
            diag?.dataset?.library_counts
              ? `Library images: ${diag.dataset.library_counts.alphabet} alphabet, ${diag.dataset.library_counts.emergency} emergency (${diag.dataset.library_counts.total} total)`
              : null
          }
        />
      </div>

      {/* Per-class breakdown if loaded */}
      {staticOk && diag?.models?.static?.metrics?.per_class && (
        <section className="card-surface p-6">
          <h2 className="text-base font-bold text-slate-900 mb-3">
            Per-Class Test F1 Score (A–Z Alphabet Model)
          </h2>
          <div className="grid grid-cols-4 gap-2 sm:grid-cols-7 md:grid-cols-9 xl:grid-cols-12">
            {Object.entries(diag.models.static.metrics.per_class).map(([cls, m]) => (
              <div
                key={cls}
                className="rounded-xl border border-sky-100 bg-sky-50/60 p-2 text-center"
              >
                <div className="text-sm font-bold text-slate-900">{cls}</div>
                <div className="text-[11px] font-semibold text-sky-700">
                  {(m.f1 * 100).toFixed(0)}%
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
