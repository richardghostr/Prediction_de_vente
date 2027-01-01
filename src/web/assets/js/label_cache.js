// M06-L10-BIS (UX-118) : cache des descriptions du référentiel produits, par (espace, code). Module pur (aucun import).
// Une entrée vit TTL_MS (60 s) ; les entrées expirées sont RETIRÉES à chaque usage (elles restaient en mémoire toute la
// session : une par référence vue, tous espaces confondus) et le nombre d'entrées est borné (les plus anciennes
// partent d'abord). Même règle que le cache des lectures (UX-100).
export const TTL_MS = 60_000;
export const MAX_ENTRIES = 2000;

export function makeLabelCache({ ttl = TTL_MS, max = MAX_ENTRIES } = {}) {
  const m = new Map();                     // clé → { t, item|null }, dans l'ordre d'écriture
  return {
    fresh(key, now) { const h = m.get(key); return !!h && now - h.t <= ttl; },
    item(key) { return m.get(key)?.item ?? null; },
    set(key, item, now) { m.delete(key); m.set(key, { t: now, item }); },
    prune(now) {
      for (const [k, v] of m) if (now - v.t > ttl) m.delete(k);
      while (m.size > max) m.delete(m.keys().next().value);
    },
    clear() { m.clear(); },
    get size() { return m.size; },
  };
}
