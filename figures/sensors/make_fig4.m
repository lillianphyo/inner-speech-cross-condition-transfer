addpath(fileparts(mfilename('fullpath')));
S = sensors_style();
C = read_runs(fullfile(S.runs, 'overt_channels'));
R = read_runs(fullfile(S.runs, 'revision_r1', 'overt_channels_random'));
B = read_runs(fullfile(S.runs, 'honest_transfer'));
N = read_runs(fullfile(S.runs, 'honest_transfer_8_30'));
G = read_runs(fullfile(S.runs, 'honest_transfer_30_100'));

fig_w = 19.5; fig_h = 8.4;
f = new_fig(fig_w, fig_h);
bottom = 2.0; top = 1.6; ax_h = fig_h - bottom - top;
ymax = 0.75;

function m = overt_means(T, cond)
  m = subj_means(T, pick(T, 'condition', cond, 'arm', 'source_only'));
  if numel(m) ~= 10, error('overt_means: %s has %d subjects', cond, numel(m)); end
end

function mark_ci(ax, x, m, marker, col, face)
  errbar(ax, x, mean(m), ci95(m), 0.035);
  plot(ax, x, mean(m), marker, 'markersize', 5.5, 'markeredgecolor', col, 'markerfacecolor', face, 'linewidth', 0.9);
end

n_draws = 20;
groups = struct('size', {3, 9}, 'left', {'left_primary_strip', 'left_sensorimotor'}, 'right', {'right_primary_strip', 'right_sensorimotor'}, 'label', {sprintf('3 electrodes\n(primary strip)'), sprintf('9 electrodes\n(sensorimotor)')});
refs = struct('cond', {'peripheral', 'all'}, 'x', {2.95, 3.4}, 'label', {sprintf('16\nperipheral'), sprintf('all\n128')});
rand_col = [0.62 0.62 0.62];
ya = [0.2 0.48];

ax1 = axes('position', [1.2 / fig_w, bottom / fig_h, 7.2 / fig_w, ax_h / fig_h]);
hold(ax1, 'on');
set(ax1, 'xlim', [0.45 3.7], 'ylim', ya, 'xtick', [], 'ytick', 0.2:0.05:0.45, 'yticklabel', arrayfun(@(v) sprintf('%.2f', v), 0.2:0.05:0.45, 'uniformoutput', false));
label_y = ya(1) - 0.012;
printf('%-22s overt-only (recomputed)\n', 'condition');
for gi = 1:numel(groups)
  draws = zeros(n_draws, 1);
  for di = 1:n_draws
    draws(di) = mean(overt_means(R, sprintf('random_%d_%d', groups(gi).size, di - 1)));
  end
  ml = overt_means(R, groups(gi).left);
  mr = overt_means(R, groups(gi).right);
  if max(abs(ml - overt_means(C, groups(gi).left))) > 1e-12 || max(abs(mr - overt_means(C, groups(gi).right))) > 1e-12
    error('anatomical sets differ between the two runs');
  end
  printf('random_%d (%d draws)    mean %.4f, range %.4f-%.4f\n', groups(gi).size, n_draws, mean(draws), min(draws), max(draws));
  printf('%-22s %.4f [%.3f,%.3f]  above %d/%d draws\n', groups(gi).left, mean(ml), mean(ml) - ci95(ml), mean(ml) + ci95(ml), sum(mean(ml) > draws), n_draws);
  printf('%-22s %.4f [%.3f,%.3f]  above %d/%d draws\n', groups(gi).right, mean(mr), mean(mr) - ci95(mr), mean(mr) + ci95(mr), sum(mean(mr) > draws), n_draws);
  line(ax1, [gi - 0.42, gi + 0.42], [mean(draws) mean(draws)], 'color', rand_col, 'linewidth', 1.4);
  subj_dots(ax1, gi - 0.22, draws, 0.14, rand_col, 3);
  mark_ci(ax1, gi + 0.12, ml, 'o', S.overt, S.overt);
  mark_ci(ax1, gi + 0.32, mr, 's', S.vermilion, S.vermilion);
  text(ax1, gi, label_y, groups(gi).label, 'horizontalalignment', 'center', 'verticalalignment', 'top', 'fontsize', 8);
end
line(ax1, [2.62 2.62], ya, 'color', [0.75 0.75 0.75], 'linewidth', 0.5);
for ri = 1:numel(refs)
  m = overt_means(C, refs(ri).cond);
  printf('%-22s %.4f [%.3f,%.3f]\n', refs(ri).cond, mean(m), mean(m) - ci95(m), mean(m) + ci95(m));
  mark_ci(ax1, refs(ri).x, m, 'd', [0.2 0.2 0.2], [1 1 1]);
  text(ax1, refs(ri).x, label_y, refs(ri).label, 'horizontalalignment', 'center', 'verticalalignment', 'top', 'fontsize', 8);
end
chance_line(ax1, false);
key = {'o', rand_col, rand_col, 3, sprintf('random draw (%d per size)', n_draws); '', rand_col, rand_col, 0, 'mean of the random draws'; 'o', S.overt, S.overt, 5.5, 'left-hemisphere set'; 's', S.vermilion, S.vermilion, 5.5, 'right-hemisphere set'; 'd', [0.2 0.2 0.2], [1 1 1], 5.5, 'reference set'};
for k = 1:size(key, 1)
  yk = ya(2) - 0.011 - (k - 1) * 0.0185;
  if isempty(key{k, 1})
    line(ax1, [0.53 0.67], [yk yk], 'color', rand_col, 'linewidth', 1.4);
  else
    plot(ax1, 0.6, yk, key{k, 1}, 'markersize', key{k, 4}, 'markeredgecolor', key{k, 2}, 'markerfacecolor', key{k, 3}, 'linewidth', 0.9);
  end
  text(ax1, 0.72, yk, key{k, 5}, 'verticalalignment', 'middle', 'fontsize', 7);
end
ylabel(ax1, 'Overt-only accuracy');
panel_label(ax1, 'a', 'EEGNet, overt-only, sets of equal size');

models = {'EEGNet', 'ShallowConvNet', 'CSP+LDA', 'Riemannian'};
arms = {'source_only', 'target_only', 'transfer'};
shuf = {'shuffle_source', 'shuffle_target', 'shuffle_transfer'};
cols = {S.overt, S.inner, S.transfer};
bands = struct('name', {'broadband', '8-30 Hz', '30-100 Hz'}, 'T', {B, N, G}, 'dx', {-0.095, 0, 0.095});

function m = band_means(T, model, arm)
  mask = pick(T, 'window', 'action', 'model', model, 'arm', arm, 'train_fraction', '1.0');
  m = subj_means(T, mask);
end

ax2 = axes('position', [9.6 / fig_w, bottom / fig_h, 9.6 / fig_w, ax_h / fig_h]);
hold(ax2, 'on');
set(ax2, 'xlim', [0.4 4.6], 'ylim', [0 ymax], 'xtick', [], 'ytick', 0:0.1:0.7);
slope = hatch_slope(ax2);
bw = 0.08;
shuf_col = [0.45 0.45 0.45];
printf('%-15s %-12s broadband             8-30 Hz               30-100 Hz             shuffle broad / 8-30 / 30-100\n', 'model', 'arm');
for mi = 1:numel(models)
  for ai = 1:numel(arms)
    xc = mi + (ai - 2) * 0.32;
    means = zeros(1, 3); tops = zeros(1, 3); cells = cell(1, 3); shuf_txt = cell(1, 3);
    for bi = 1:3
      T = bands(bi).T;
      m = band_means(T, models{mi}, arms{ai});
      means(bi) = mean(m); tops(bi) = mean(m) + ci95(m);
      cells{bi} = sprintf('%.4f [%.3f,%.3f]', mean(m), mean(m) - ci95(m), mean(m) + ci95(m));
      x = xc + bands(bi).dx;
      switch bi
        case 1, draw_bar(ax2, x - bw / 2, x + bw / 2, mean(m), cols{ai}, false, slope);
        case 2, patch(ax2, [x - bw / 2, x + bw / 2, x + bw / 2, x - bw / 2], [0 0 mean(m) mean(m)], [1 1 1], 'edgecolor', cols{ai}, 'linewidth', 0.9);
        case 3, draw_bar(ax2, x - bw / 2, x + bw / 2, mean(m), cols{ai}, true, slope);
      end
      errbar(ax2, x, mean(m), ci95(m), 0.02);
      if any(pick(T, 'model', models{mi}, 'arm', shuf{ai}))
        sm = band_means(T, models{mi}, shuf{ai});
        line(ax2, [x - bw / 2 - 0.015, x + bw / 2 + 0.015], [mean(sm) mean(sm)], 'color', shuf_col, 'linewidth', 1.4);
        shuf_txt{bi} = sprintf('%.3f', mean(sm));
      else
        shuf_txt{bi} = 'n/a';
      end
    end
    printf('%-15s %-12s %s  %s  %s  %s / %s / %s\n', models{mi}, arms{ai}, cells{:}, shuf_txt{:});
    if ai == 1
      text(ax2, xc + bands(1).dx - bw / 2, max(tops) + 0.015, sprintf('%.2f\\rightarrow%.2f\\rightarrow%.2f', means), 'horizontalalignment', 'left', 'fontsize', 7, 'fontweight', 'bold');
    end
  end
  text(ax2, mi, -0.015, models{mi}, 'rotation', 30, 'horizontalalignment', 'right', 'verticalalignment', 'top', 'fontsize', 8);
end
chance_line(ax2, false);
panel_label(ax2, 'b', 'all 128 channels, band-pass');

ov = axes('position', [0 0 1 1], 'visible', 'off', 'xlim', [0 fig_w], 'ylim', [0 fig_h]);
hold(ov, 'on');
sw = 0.4; sh = 0.28;
y1 = fig_h - 0.5; y2 = fig_h - 0.95;
items = {1.2, S.overt, 'overt-only (train overt, test overt)'; 6.6, S.inner, 'inner-only'; 8.8, S.transfer, 'overt\rightarrowinner transfer'};
for k = 1:3
  x = items{k, 1};
  patch(ov, [x x + sw x + sw x], [y1 y1 y1 + sh y1 + sh], items{k, 2}, 'edgecolor', items{k, 2});
  text(ov, x + sw + 0.12, y1 + sh / 2, items{k, 3}, 'verticalalignment', 'middle', 'fontsize', 8);
end
x = 1.2;
patch(ov, [x x + sw x + sw x], [y2 y2 y2 + sh y2 + sh], [0.3 0.3 0.3], 'edgecolor', [0.3 0.3 0.3]);
text(ov, x + sw + 0.12, y2 + sh / 2, 'filled: broadband', 'verticalalignment', 'middle', 'fontsize', 8);
x = 4.4;
patch(ov, [x x + sw x + sw x], [y2 y2 y2 + sh y2 + sh], [1 1 1], 'edgecolor', [0.3 0.3 0.3], 'linewidth', 0.9);
text(ov, x + sw + 0.12, y2 + sh / 2, 'hollow: 8-30 Hz', 'verticalalignment', 'middle', 'fontsize', 8);
x = 7.4;
patch(ov, [x x + sw x + sw x], [y2 y2 y2 + sh y2 + sh], [1 1 1], 'edgecolor', [0.3 0.3 0.3], 'linewidth', 0.6);
for xs = (x - sh):(sw / 3.5):(x + sw)
  xa = max(x, xs); xb = min(x + sw, xs + sh);
  if xa < xb, line(ov, [xa xb], y2 + ([xa xb] - xs), 'color', [0.3 0.3 0.3], 'linewidth', 0.6); end
end
text(ov, x + sw + 0.12, y2 + sh / 2, 'hatched: 30-100 Hz', 'verticalalignment', 'middle', 'fontsize', 8);
x = 11.0;
line(ov, [x x + sw], [y2 + sh / 2, y2 + sh / 2], 'color', shuf_col, 'linewidth', 1.4);
text(ov, x + sw + 0.12, y2 + sh / 2, 'shuffled-label control of the same arm', 'verticalalignment', 'middle', 'fontsize', 8);
text(ov, fig_w - 0.3, 0.12, 'action window; bars/markers: mean, whiskers: 95% t-CI over n = 10 subjects; dashed: chance = 0.25', 'horizontalalignment', 'right', 'verticalalignment', 'bottom', 'fontsize', 7, 'color', [0.3 0.3 0.3]);

save_fig(f, S.here, 'fig4_channels_band');
