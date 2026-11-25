function subj_dots(ax, x, vals, halfwidth, col, sz)
  if nargin < 6, sz = 2.2; end
  n = numel(vals);
  jit = linspace(-halfwidth, halfwidth, n);
  [~, order] = sort(vals);
  xs = x + jit(order);
  vals = vals(:)';
  plot(ax, xs, vals, 'o', 'markersize', sz, 'markeredgecolor', col, 'markerfacecolor', col, 'linewidth', 0.3);
end
