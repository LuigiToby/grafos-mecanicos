const modeButton = document.getElementById('mode-toggle');

function applyTheme(isLight) {
  document.body.classList.toggle('light-mode', isLight);
  modeButton.textContent = isLight ? '●' : '○';
  modeButton.setAttribute('aria-pressed', String(isLight));
}

function restoreTheme() {
  try {
    applyTheme(localStorage.getItem('mode') === 'light');
  } catch {
    // Keep the current page theme if browser storage is unavailable.
  }
}

restoreTheme();
window.addEventListener('pageshow', (event) => {
  if (event.persisted) restoreTheme();
});
modeButton.hidden = false;
modeButton.addEventListener('click', () => {
  const isLight = !document.body.classList.contains('light-mode');
  applyTheme(isLight);
  try {
    localStorage.setItem('mode', isLight ? 'light' : 'dark');
  } catch {
    // The current page already uses the selected theme.
  }
});
