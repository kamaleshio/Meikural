/**
 * auth.ts - Client-side administrative API key and session token resolver
 * Resolves authentication token from server-injected ephemeral session variable,
 * localStorage, or user-configured key.
 */

export const getClientApiKey = (): string => {
  if (typeof window !== 'undefined') {
    if ((window as any).__MEIKURAL_SESSION_TOKEN__) {
      return (window as any).__MEIKURAL_SESSION_TOKEN__;
    }
    if ((window as any).__MEIKURAL_API_KEY__) {
      return (window as any).__MEIKURAL_API_KEY__;
    }
    const stored = localStorage.getItem('meikural_api_key');
    if (stored) return stored;
  }
  return '';
};
