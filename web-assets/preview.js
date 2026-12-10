for (const button of document.querySelectorAll('.portfolio-demo-play')) {
  const video = button.closest('figure').querySelector('video');

  video.controls = false;
  button.hidden = false;
  button.addEventListener('click', () => {
    video.controls = true;
    video.focus({ preventScroll: true });
    button.hidden = true;

    video.play().catch(() => {
      // The native player remains available if playback cannot start.
    });
  });
}
