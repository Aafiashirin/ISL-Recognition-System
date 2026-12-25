import React, { useEffect, useState } from 'react';
import { Navbar } from './components/Navbar';
import { HomePage } from './pages/HomePage';
import { LiveRecognitionPage } from './pages/LiveRecognitionPage';
import { GestureLibraryPage } from './pages/GestureLibraryPage';
import { HistoryPage } from './pages/HistoryPage';
import { AboutPage } from './pages/AboutPage';
import { DiagnosticsPage } from './pages/DiagnosticsPage';
import { api } from './api';
import { loadHistory } from './utils/history';

export default function App() {
  const [activePage, setActivePage] = useState('home');
  const [liveInitialMode, setLiveInitialMode] = useState('alphabet');
  const [apiHealthy, setApiHealthy] = useState(false);
  const [modelInfo, setModelInfo] = useState(null);
  const [history, setHistory] = useState(() => loadHistory());

  useEffect(() => {
    let mounted = true;
    const check = async () => {
      try {
        const [h, m] = await Promise.all([api.health(), api.modelInfo()]);
        if (!mounted) return;
        setApiHealthy(h.status === 'ok');
        setModelInfo(m);
      } catch {
        if (!mounted) return;
        setApiHealthy(false);
      }
    };
    check();
    const timer = setInterval(check, 20000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  const handlePractice = (mode = 'alphabet') => {
    setLiveInitialMode(mode);
    setActivePage('live');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const navigate = (page) => {
    setActivePage(page);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="flex min-h-screen flex-col">
      <Navbar activePage={activePage} onNavigate={navigate} apiHealthy={apiHealthy} />

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6 lg:px-8">
        {activePage === 'home' && (
          <HomePage onNavigate={navigate} modelInfo={modelInfo} apiHealthy={apiHealthy} />
        )}
        {activePage === 'live' && (
          <LiveRecognitionPage
            modelInfo={modelInfo}
            initialMode={liveInitialMode}
            onHistoryUpdate={setHistory}
          />
        )}
        {activePage === 'library' && (
          <GestureLibraryPage onPractice={handlePractice} />
        )}
        {activePage === 'history' && (
          <HistoryPage entries={history} onHistoryChange={setHistory} />
        )}
        {activePage === 'diagnostics' && <DiagnosticsPage />}
        {activePage === 'about' && <AboutPage modelInfo={modelInfo} />}
      </main>

      <footer className="border-t border-sky-100 bg-white/80 py-5 text-center text-xs text-slate-500">
        <div className="mx-auto max-w-7xl px-4">
          Real-Time Indian Sign Language Recognition System • Academic AI/ML Project • Built with MediaPipe, TensorFlow/Keras, FastAPI &amp; React
        </div>
      </footer>
    </div>
  );
}
