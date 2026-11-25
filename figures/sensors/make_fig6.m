addpath(fileparts(mfilename('fullpath')));
S = sensors_style();
rev = fullfile(S.runs, 'revision_r1');
weights = {'0', '0.01', '0.1', '1', '10', '100'};
dirs = {'mmd_reference', 'mmd_l0.01', 'mmd_l0.1', 'mmd_l1.0', 'mmd_l10.0', 'mmd_l100.0'};
models = {'EEGNet', 'ShallowConvNet'};
nw = numel(weights);

function [mu, h] = col_stats(T, mask, field)
  if ~strcmp(field, 'accuracy'), T.accuracy = str2double(T.(field)); end
  m = subj_means(T, mask);
  if numel(m) ~= 10 || any(isnan(m)), error('col_stats: %s needs 10 complete subjects', field); end
  mu = mean(m); h = ci95(m);
end

function h = series(ax, x, mu, ci, style, col, face, lw, ms)
  for i = 1:numel(x)
    if ~isnan(ci(i))
      line(ax, [x(i) x(i)], [mu(i) - ci(i), mu(i) + ci(i)], 'color', col, 'linewidth', lw * 0.75);
    end
  end
  h = plot(ax, x, mu, style, 'color', col, 'markerfacecolor', face, 'markeredgecolor', col, 'markersize', ms, 'linewidth', lw);
end

fields = {'accuracy', 'mmd2_train_end', 'mmd2_heldout_end', 'mmd2_train_null_end', 'mmd2_heldout_null_end'};
mu = nan(numel(models), nw, numel(fields)); ci = mu;
smu = nan(numel(models), nw); sci = smu;
for wi = 1:nw
  T = read_runs(fullfile(rev, dirs{wi}));
  if wi == 1
    arm = 'transfer';
  else
    arm = 'mmd';
    if ~all(str2double(T.mmd_weight) == str2double(weights{wi})), error('%s: unexpected mmd_weight', dirs{wi}); end
  end
  for mi = 1:numel(models)
    mask = pick(T, 'window', 'action', 'model', models{mi}, 'arm', arm);
    for fi = 1:numel(fields)
      [mu(mi, wi, fi), ci(mi, wi, fi)] = col_stats(T, mask, fields{fi});
    end
    if wi > 1
      [smu(mi, wi), sci(mi, wi)] = col_stats(T, pick(T, 'window', 'action', 'model', models{mi}, 'arm', 'shuffle_mmd'), 'accuracy');
    end
  end
end

printf('%-15s %-6s accuracy [95%% t-CI]     shuffled               MMD2 train (ref)   MMD2 held-out (ref)\n', 'model', 'weight');
for mi = 1:numel(models)
  for wi = 1:nw
    printf('%-15s %-6s %.4f [%.3f,%.3f]  %.4f [%.3f,%.3f]  %.4f (%.4f)    %.4f (%.4f)\n', models{mi}, weights{wi}, mu(mi, wi, 1), mu(mi, wi, 1) - ci(mi, wi, 1), mu(mi, wi, 1) + ci(mi, wi, 1), smu(mi, wi), smu(mi, wi) - sci(mi, wi), smu(mi, wi) + sci(mi, wi), mu(mi, wi, 2), mu(mi, wi, 4), mu(mi, wi, 3), mu(mi, wi, 5));
  end
end

acc_all = [reshape(mu(:, :, 1) + ci(:, :, 1), 1, []), reshape(mu(:, :, 1) - ci(:, :, 1), 1, []), reshape(smu + sci, 1, []), reshape(smu - sci, 1, [])];
acc_lim = [min(0.20, floor(min(acc_all) * 50) / 50), max(0.32, ceil(max(acc_all) * 50) / 50)];
mmd_top = ceil(max(max(mu(:, :, 3) + ci(:, :, 3))) / 0.02) * 0.02;
mmd_lim = [0, mmd_top + 0.008];
fmt2 = @(v) arrayfun(@(t) sprintf('%.2f', t), v, 'uniformoutput', false);

fig_w = 17; fig_h = 11.6;
f = new_fig(fig_w, fig_h);
left = 1.45; gap = 0.5; right = 0.3;
ax_w = (fig_w - left - right - gap) / 2;
x = 1:nw; off = 0.09;
shuf_col = [0.55 0.55 0.55];
train_col = S.overt; held_col = S.vermilion;

for mi = 1:numel(models)
  x0 = (left + (mi - 1) * (ax_w + gap)) / fig_w;
  ax = axes('position', [x0, 6.15 / fig_h, ax_w / fig_w, 3.3 / fig_h]);
  hold(ax, 'on');
  yt = acc_lim(1):0.02:acc_lim(2);
  mt = 0:0.04:mmd_top;
  set(ax, 'xlim', [0.5 nw + 0.5], 'ylim', acc_lim + [0 0.006], 'xtick', x, 'xticklabel', weights, 'ytick', yt, 'yticklabel', fmt2(yt));
  chance_line(ax, false);
  series(ax, x + off, smu(mi, :), sci(mi, :), '--s', shuf_col, [1 1 1], 0.7, 3.5);
  series(ax, x - off, mu(mi, :, 1), ci(mi, :, 1), '-o', S.purple, S.purple, 1.1, 4.5);
  if mi == 1, ylabel(ax, 'Inner-speech accuracy'); else, set(ax, 'yticklabel', []); end
  panel_label(ax, char('a' + mi - 1), [models{mi} ', accuracy on inner speech']);

  ax = axes('position', [x0, 1.5 / fig_h, ax_w / fig_w, 3.5 / fig_h]);
  hold(ax, 'on');
  set(ax, 'xlim', [0.5 nw + 0.5], 'ylim', mmd_lim, 'xtick', x, 'xticklabel', weights, 'ytick', mt, 'yticklabel', fmt2(mt));
  plot(ax, x, mu(mi, :, 4), '--', 'color', train_col, 'linewidth', 0.8);
  plot(ax, x, mu(mi, :, 5), '--', 'color', held_col, 'linewidth', 0.8);
  series(ax, x - off / 2, mu(mi, :, 2), ci(mi, :, 2), '-o', train_col, train_col, 1.1, 4.5);
  series(ax, x + off / 2, mu(mi, :, 3), ci(mi, :, 3), '-s', held_col, held_col, 1.1, 4.5);
  xlabel(ax, 'MMD penalty weight');
  if mi == 1, ylabel(ax, 'MMD^2 of the selected model'); else, set(ax, 'yticklabel', []); end
  panel_label(ax, char('c' + mi - 1), [models{mi} ', overt-inner discrepancy']);
end

ov = axes('position', [0 0 1 1], 'visible', 'off', 'xlim', [0 fig_w], 'ylim', [0 fig_h]);
hold(ov, 'on');
sw = 0.6;
y1 = fig_h - 0.4; y2 = fig_h - 0.85; y3 = fig_h - 1.3;
function key(ov, x, y, sw, style, col, face, lw, ms, label)
  plot(ov, [x, x + sw / 2, x + sw], [y y y], style, 'color', col, 'linewidth', lw, 'markersize', 0.1);
  if ms > 0
    plot(ov, x + sw / 2, y, style(end), 'markersize', ms, 'markeredgecolor', col, 'markerfacecolor', face, 'linewidth', lw);
  end
  text(ov, x + sw + 0.15, y, label, 'verticalalignment', 'middle', 'fontsize', 8);
end
key(ov, left, y1, sw, '-o', S.purple, S.purple, 1.1, 4.5, 'overt\rightarrowinner transfer with MMD penalty (weight 0: no penalty)');
key(ov, 10.6, y1, sw, '--s', shuf_col, [1 1 1], 0.7, 3.5, 'same arm, shuffled training labels');
key(ov, left, y2, sw, '-o', train_col, train_col, 1.1, 4.5, 'MMD^2, training sets');
key(ov, 5.6, y2, sw, '-s', held_col, held_col, 1.1, 4.5, 'MMD^2, held-out sets');
line(ov, [left, left + sw], [y3 y3], 'color', train_col, 'linestyle', '--', 'linewidth', 0.8);
line(ov, [left + sw + 0.15, left + 2 * sw + 0.15], [y3 y3], 'color', held_col, 'linestyle', '--', 'linewidth', 0.8);
text(ov, left + 2 * sw + 0.3, y3, 'matched-size reference: MMD^2 expected when both sets come from one distribution', 'verticalalignment', 'middle', 'fontsize', 8);
text(ov, fig_w - right, 0.1, 'action window; markers: mean, whiskers: 95% t-CI over n = 10 subjects (3 seeds each); black dashed: chance = 0.25', 'horizontalalignment', 'right', 'verticalalignment', 'bottom', 'fontsize', 7, 'color', [0.3 0.3 0.3]);

save_fig(f, S.here, 'fig6_mmd_weights');
