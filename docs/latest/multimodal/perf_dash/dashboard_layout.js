(() => {
  // The playbook can hide its navigation and widen the iframe in a narrow window.
  const page = window.frameElement ? window.parent : window;
  const narrowPage = page.matchMedia('(max-width: 1024px)');
  const narrowChart = window.matchMedia('(max-width: 640px)');

  function updateFilters() {
    const useDrawer = narrowPage.matches || narrowChart.matches;
    document.documentElement.classList.toggle('compact-filters', useDrawer);
    if (!useDrawer) document.querySelector('.sidebar.mobile-open .sidebar-close')?.click();
  }

  narrowPage.addEventListener('change', updateFilters);
  narrowChart.addEventListener('change', updateFilters);
  updateFilters();
})();
