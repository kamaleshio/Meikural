import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './index.css';
import App from './App.tsx';
import { getClientApiKey } from './utils/auth.ts';

// Global API authentication interceptor
// Automatically attaches X-API-Key or Bearer session token to internal REST requests
if (typeof window !== 'undefined') {
  const originalFetch = window.fetch;
  window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    // Attach credentials to internal backend endpoints
    if (url.startsWith('/') || url.includes(window.location.host)) {
      const token = getClientApiKey();
      if (token) {
        const headers = new Headers(init?.headers || {});
        if (!headers.has('X-API-Key') && !headers.has('Authorization')) {
          headers.set('X-API-Key', token);
        }
        return originalFetch(input, { ...init, headers });
      }
    }
    return originalFetch(input, init);
  };
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
