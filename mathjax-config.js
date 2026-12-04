const mathjaxConfig = {
  tex2jax: {
    inlineMath: [['$', '$'], ['\\(', '\\)']],
    displayMath: [['$$', '$$'], ['\\[', '\\]']],
    processEscapes: true,
    ignoreClass: 'tex2jax_ignore',
    processClass: 'has-jax'
  }
};

if (window.MathJax && window.MathJax.Hub) {
  window.MathJax.Hub.Config(mathjaxConfig);
  window.MathJax.Hub.Queue(['Typeset', window.MathJax.Hub]);
} else {
  window.MathJax = mathjaxConfig;
}