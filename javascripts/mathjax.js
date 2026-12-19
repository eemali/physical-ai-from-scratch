// MathJax setup for Material for MkDocs.
// The site loads pages without a full reload (navigation.instant), so math must be
// re-rendered on every page change, not only on the first load.
window.MathJax = {
  // Load extensions up front. MathJax would otherwise fetch them on demand, and that
  // fetch races with the re-render below, leaving commands such as \boldsymbol
  // drawn as red text instead of math.
  loader: { load: ["[tex]/boldsymbol"] },
  tex: {
    packages: { "[+]": ["boldsymbol"] },
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};

document$.subscribe(() => {
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});
