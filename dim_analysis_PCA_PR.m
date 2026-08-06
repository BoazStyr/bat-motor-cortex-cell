%% PCA-based dimensionality of motor cortex population activity within a wingbeat cycle
%
% For each unit, spikes are assigned to phase bins spanning one wingbeat
% cycle (0 to 2*pi) and convolved with a Gaussian kernel. Firing rates are
% then averaged within each wingbeat group.Concatenating
% group means across all wingbeat groups gives one activity trace per
% unit. Units that did not pass an independent spike-count consistency
% test (see below) are excluded, as are any remaining silent units. 
%
% Dimensionality is summarized three ways: EV90, the number of PCs needed
% to explain 90% of variance; the participation ratio (PR) of the full
% eigenvalue spectrum; and an extended participation ratio computed on
% only the eigenvalues beyond the 50% cumulative-variance point,
% renormalized to sum to 1. All metrics are also expressed relative to
% the number of units, to allow comparison across populations of
% different sizes.
%
%
%
% INPUT: 
%
%   spike_tables    1 x nUnits cell array. spike_tables{n} is itself a
%                    1 x nWingbeatGroups cell array; spike_tables{n}{g} is
%                    an [nSpikes x 3] matrix of spikes fired by unit n
%                    during wingbeat group g, with columns:
%                       col 1: phase within the wingbeat (radians, 0 to 2*pi)
%                       col 2: wingbeat number within its flight
%                       col 3: flight number
%                    Every wingbeat -- including silent ones -- must be
%                    represented in some spike's (wingbeat, flight) pair
%                    or via a NaN-phase placeholder row, so that silent
%                    wingbeats are counted rather than omitted.
%
%   ff_sig_ratio     [nUnits x 1] vector. Fraction of each unit's wingbeat
%                    groups that passed an independent spike-count
%                    consistency test (chi-squared test against Poisson
%                    variability, computed elsewhere).
%
%
%
% OUTPUT
%
%   results   struct with the concatenated group-mean activity matrix,
%             the PCA variance-explained spectrum, EV90, PR, and extended
%             PR (absolute and relative to unit count).


%% Parameters

n_phase_bins    = 125;   % phase bins spanning one wingbeat cycle
sigma_ms        = 5;     % Gaussian smoothing kernel, in ms (bins treated as ~1 ms each)
active_wb_thresh = 0.7;  % wingbeat groups with fewer active wingbeats than this are zeroed
ff_thresh       = 0.5;   % minimum consistency ratio (ff_sig_ratio) to keep a unit
core_EV_thresh  = 50;    % cumulative variance (%) defining the "core" vs. "extended" spectrum

dt = 1; % ms per bin, used only to convert rates to Hz and sigma to bins


%% Build the Gaussian smoothing kernel

sigma = sigma_ms / dt;
half_width = round(4 * sigma);
x = -half_width:half_width;
kernel = exp(-(x.^2) / (2 * sigma^2));
kernel = kernel / sum(kernel);


%% Per-unit, per-wingbeat-group mean firing rate traces

n_units = numel(spike_tables);
unit_matrix = zeros(n_units, n_phase_bins);

for n = 1:n_units

    n_groups = numel(spike_tables{n});
    group_means = zeros(1, n_phase_bins * n_groups);

    for g = 1:n_groups

        spike_table = spike_tables{n}{g};
        wb_spike_mat = spikes_to_wingbeat_phase_matrix(spike_table, n_phase_bins);

        active_ratio = sum(sum(wb_spike_mat, 2) > 0) / size(wb_spike_mat, 1);

        pad_len = ceil(5 * sigma);
        padded = padarray(wb_spike_mat, [0 pad_len], 'symmetric');
        convolved = conv2(double(padded), kernel, 'same');
        rate_hz = convolved(:, pad_len+1:end-pad_len) * (1000 / dt);

        if active_ratio >= active_wb_thresh
            group_mean = mean(rate_hz, 1);
        else
            group_mean = zeros(1, n_phase_bins); % too few active wingbeats: zero rather than estimate from noise
        end

        group_means((g-1)*n_phase_bins+1 : g*n_phase_bins) = group_mean;

    end

    unit_matrix(n, :) = group_means;

end


%% Exclude inconsistent and silent units

consistent = ff_sig_ratio >= ff_thresh;
m = unit_matrix(consistent, :);

active = sum(m, 2) > 0;
m = m(active, :);

n_active_consistent_units = size(m, 1);
fprintf('%d/%d units used (consistency + active filters)\n', n_active_consistent_units, n_units);
if n_active_consistent_units < 50
    fprintf('Note: unit-normalized metrics were only reported for paths with >= 50 units.\n');
end


%% Soft-normalize and run PCA

fr_range = max(m, [], 2) - min(m, [], 2);
m_normed = m ./ (fr_range + 5);

[~, ~, latent] = pca(m_normed');

EV = latent / sum(latent) * 100;
cumEV = cumsum(EV);

EV90 = find(cumEV >= 90, 1, 'first');
EV90_rel = EV90 / numel(EV);
cumEV_x_rel = (1:numel(cumEV)) / n_active_consistent_units; % "PC# / Unit#"


%% Participation ratio (full spectrum) and extended participation ratio (tail beyond core_EV_thresh)

PR = sum(latent)^2 / sum(latent.^2);
PR_rel = PR / numel(EV);

core_idx = find(cumEV >= core_EV_thresh, 1, 'first');

if isempty(core_idx) || core_idx == numel(EV)
    ext_PR = NaN;
    ext_PR_rel = NaN;
else
    tail_EV = EV(core_idx+1:end);
    tail_EV = tail_EV / sum(tail_EV);
    ext_PR = 1 / sum(tail_EV.^2);
    ext_PR_rel = ext_PR / numel(tail_EV);
end


%% Collect results

results = struct();
results.matrix_consistent_active = m;
results.n_active_consistent_units = n_active_consistent_units;

results.EV = EV;
results.cumEV = cumEV;
results.cumEV_x_rel = cumEV_x_rel;
results.EV90 = EV90;
results.EV90_rel = EV90_rel;

results.PR = PR;
results.PR_rel = PR_rel;
results.ext_PR = ext_PR;
results.ext_PR_rel = ext_PR_rel;

results.parameters.n_phase_bins = n_phase_bins;
results.parameters.sigma_ms = sigma_ms;
results.parameters.active_wb_thresh = active_wb_thresh;
results.parameters.ff_thresh = ff_thresh;
results.parameters.core_EV_thresh = core_EV_thresh;

% save('dimensionality_results.mat', 'results');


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