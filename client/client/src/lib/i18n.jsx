import { createContext, useCallback, useContext, useMemo, useState } from 'react';

import { en, sw } from './strings';

const DICTS = { en, sw };
const LangContext = createContext(null);
const STORE = 'sauti.lang';

export function LanguageProvider({ children }) {
  const [lang, setLangState] = useState(() => localStorage.getItem(STORE) || 'en');
  const setLang = useCallback((l) => {
    localStorage.setItem(STORE, l);
    document.documentElement.lang = l;
    setLangState(l);
  }, []);
  const t = useCallback((key, vars = {}) => {
    const s = DICTS[lang]?.[key] ?? en[key] ?? key;
    return s.replace(/\{(\w+)\}/g, (_, k) => (vars[k] ?? `{${k}}`));
  }, [lang]);
  const value = useMemo(() => ({ lang, setLang, t }), [lang, setLang, t]);
  return <LangContext.Provider value={value}>{children}</LangContext.Provider>;
}

export function useLang() {
  return useContext(LangContext);
}
