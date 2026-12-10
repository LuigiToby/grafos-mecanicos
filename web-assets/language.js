const siteLanguage = {
  read() {
    try {
      const saved = localStorage.getItem('site-language');
      if (['en', 'es', 'fr'].includes(saved)) return saved;
    } catch {
      // The site can render its default language without storage.
    }
    return 'en';
  },
  save(language) {
    try {
      localStorage.setItem('site-language', language);
    } catch {
      // Language links still open their destination without storage.
    }
  },
};

for (const link of document.querySelectorAll('[data-site-language]')) {
  link.addEventListener('click', () => siteLanguage.save(link.dataset.siteLanguage));
}

if (document.body.hasAttribute('data-site-copy')) {
  const labels = [...document.querySelectorAll('[data-es]')].map(node => [node, node.textContent]);
  const links = [...document.querySelectorAll('[data-es-href]')].map(node => [node, node.getAttribute('href')]);
  const buttons = document.querySelectorAll('[data-site-copy-language]');

  function setCopy(lang) {
    document.documentElement.lang = lang;
    for (const [node, english] of labels) node.textContent = lang === 'es' ? node.dataset.es : english;
    for (const [node, english] of links) node.href = lang === 'es' ? node.dataset.esHref : english;
    for (const button of buttons) {
      button.setAttribute('aria-pressed', String(button.dataset.siteCopyLanguage === lang));
    }
    document.getElementById('mode-toggle')?.setAttribute('aria-label', lang === 'es' ? 'Tema claro' : 'Light theme');
  }

  const requested = new URLSearchParams(location.search).get('lang') || siteLanguage.read();
  setCopy(requested === 'es' ? 'es' : 'en');
  for (const button of buttons) {
    button.hidden = false;
    button.addEventListener('click', () => {
      const lang = button.dataset.siteCopyLanguage;
      siteLanguage.save(lang);
      setCopy(lang);
      const url = new URL(location.href);
      url.searchParams.set('lang', lang);
      history.replaceState(null, '', url);
    });
  }
}
