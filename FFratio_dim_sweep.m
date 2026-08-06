%% EV90 as a function of the unit consistency threshold (FFth)
%
% Recomputes EV90 (the number of PCs needed to explain 90% of variance)
% and its unit-count-normalized version (EV90/n) while progressively
% restricting the population to more consistent units, by sweeping the
% minimum spike-count consistency ratio (FFth) required to include a
% unit.
%
% INPUTS
%
%   spike_tables    1 x nUnits cell array, same format as in
%                    pca_dimensionality.m: spike_tables{n}{g} is an
%                    [nSpikes x 3] matrix of [phase, wingbeat#, flight#]
%                    for unit n during wingbeat group g.
%
%   ff_sig_ratio     [nUnits x 1] vector, fraction of each unit's wingbeat
%                    groups passing the spike-count consistency test.
%
%   For example:
%       load('path_data.mat', 'spike_tables', 'ff_sig_ratio')
%
%
% OUTPUT
%
%   results   struct with EV90 and EV90/n at each tested consistency
%             threshold, and the number of units retained at each one.


%% Parameters

n_phase_bins     = 125;             % phase bins spanning one wingbeat cycle
sigma_ms         = 5;               % Gaussian smoothing kernel, in ms
active_wb_thresh = 0.7;             % wingbeat groups with fewer active wingbeats than this are zeroed
FFth_range       = 0.3:0.1:0.85;    % consistency thresholds to sweep

dt = 1;


%% Gaussian smoothing kernel

sigma = sigma_ms / dt;
half_width = round(4 * sigma);
x = -half_width:half_width;
kernel = exp(-(x.^2) / (2 * sigma^2));
kernel = kernel / sum(kernel);


%% Per-unit group-mean traces (computed once; independent of FFth)

n_units = numel(spike_tables);
n_groups = numel(spike_tables{1});
unit_matrix = zeros(n_units, n_phase_bins * n_groups);

for n = 1:n_units

    trace = zeros(1, n_phase_bins * n_groups);
    pad_len = ceil(5 * sigma);

    for g = 1:n_groups

        spike_table = spike_tables{n}{g};
        wb_spike_mat = spikes_to_wingbeat_phase_matrix(spike_table, n_phase_bins);

        active_ratio = sum(sum(wb_spike_mat, 2) > 0) / size(wb_spike_mat, 1);
        padded = padarray(wb_spike_mat, [0 pad_len], 'symmetric');
        convolved = conv2(double(padded), kernel, 'same');
        rate_hz = convolved(:, pad_len+1:end-pad_len) * (1000 / dt);

        if active_ratio >= active_wb_thresh
            group_mean = mean(rate_hz, 1);
        else
            group_mean = zeros(1, n_phase_bins);
        end

        trace((g-1)*n_phase_bins+1 : g*n_phase_bins) = group_mean;

    end

    unit_matrix(n, :) = trace;

end


%% Sweep FFth and recompute EV90 at each threshold

n_th = numel(FFth_range);
n_neurons = nan(1, n_th);
EV90      = nan(1, n_th);
EV90_rel  = nan(1, n_th);

for i = 1:n_th

    FFth = FFth_range(i);

    m = unit_matrix(ff_sig_ratio >= FFth, :);
    m = m(sum(m, 2) > 0, :);

    n_neurons(i) = size(m, 1);
    if n_neurons(i) < 3
        continue
    end

    fr_range = max(m, [], 2) - min(m, [], 2);
    m_normed = m ./ (fr_range + 5);

    [~, ~, latent] = pca(m_normed');
    EV = latent / sum(latent) * 100;
    cumEV = cumsum(EV);

    ev90_i = find(cumEV >= 90, 1, 'first');
    if isempty(ev90_i)
        ev90_i = numel(EV);
    end

    EV90(i) = ev90_i;
    EV90_rel(i) = ev90_i / numel(EV);

    fprintf('FFth=%.2f: %d units, EV90=%d (%.2f relative)\n', FFth, n_neurons(i), ev90_i, EV90_rel(i));

end


%% Collect results

results = struct();
results.FFth_range = FFth_range;
results.n_neurons  = n_neurons;
results.EV90       = EV90;
results.EV90_rel   = EV90_rel;

results.parameters.n_phase_bins     = n_phase_bins;
results.parameters.sigma_ms         = sigma_ms;
results.parameters.active_wb_thresh = active_wb_thresh;

%% Helpers

function [spike_mat, wb_info] = spikes_to_wingbeat_phase_matrix(spike_table, n_bins)
phase = spike_table(:, 1);
wb_num = spike_table(:, 2);
flight_num = spike_table(:, 3);
wb_identity = [flight_num, wb_num];
[wb_info, ~, wb_idx] = unique(wb_identity, 'rows', 'stable');
n_wingbeats = size(wb_info, 1);
spike_mat = zeros(n_wingbeats, n_bins);
valid = ~isnan(phase);
if any(valid)
    phase_valid = phase(valid);
    wb_idx_valid = wb_idx(valid);
    bin_idx = floor(phase_valid / (2*pi) * n_bins) + 1;
    bin_idx = max(1, min(n_bins, bin_idx));
    spike_mat = accumarray([wb_idx_valid, bin_idx], 1, [n_wingbeats, n_bins]);
end
end