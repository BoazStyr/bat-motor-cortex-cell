%% Noise model for PCA dimensionality: convergence of EV90 with more flights
%
% To estimate that asymptote, we repeatedly recompute EV90 using only a 
% random subset of k flights, for k = 1 to the total number of flights, and
% fit an exponential decay model to the median EV90 as a function of k:
%
%   EV90(k) = trueDim + A * exp(-(k-1)/tau)
%
% trueDim is the asymptotic (noise-free) dimensionality estimate, and
% k_90 is the number of flights at which the noise term has decayed to
% 10% of trueDim.
%
%
%
% INPUT
%
%   spike_tables    1 x nUnits cell array. spike_tables{n} is a
%                    1 x nWingbeatGroups cell array; spike_tables{n}{g} is
%                    an [nSpikes x 3] matrix with columns:
%                       col 1: phase within the wingbeat (radians, 0 to 2*pi)
%                       col 2: wingbeat number within its flight
%                       col 3: flight number
%                    (same format as in pca_dimensionality.m)
%
%   ff_sig_ratio     [nUnits x 1] vector, fraction of each unit's wingbeat
%                    groups passing the spike-count consistency test.
%
%
% OUTPUT
%
%   results   struct with the per-k median/SE EV90 curve and the fitted
%             exponential noise model (trueDim, trueDim_norm, A, tau, R2, k_90).


%% Parameters

n_phase_bins     = 125;  % phase bins spanning one wingbeat cycle
sigma_ms         = 5;    % Gaussian smoothing kernel, in ms
active_wb_thresh = 0.7;  % wingbeat groups with fewer active wingbeats than this are zeroed
ff_thresh_fixed  = 0.1;  % consistency threshold defining the fixed unit population for this analysis
n_bootstrap      = 30;   % random flight subsamples per k (fewer if all combinations are exhausted first)

dt = 1;


%% Gaussian smoothing kernel

sigma = sigma_ms / dt;
half_width = round(4 * sigma);
x = -half_width:half_width;
kernel = exp(-(x.^2) / (2 * sigma^2));
kernel = kernel / sum(kernel);


%% Fixed unit population (determined once, using all flights)

n_units = numel(spike_tables);

all_flights = [];
for n = 1:n_units
    for g = 1:numel(spike_tables{n})
        st = spike_tables{n}{g};
        if ~isempty(st)
            all_flights = union(all_flights, unique(st(~isnan(st(:,1)), 3)));
        end
    end
end
F = numel(all_flights);
fprintf('%d unique flights found\n', F);

ff_sig_idx = find(ff_sig_ratio >= ff_thresh_fixed);
unit_matrix_full = zeros(numel(ff_sig_idx), n_phase_bins * numel(spike_tables{1}));

for i = 1:numel(ff_sig_idx)
    unit_matrix_full(i, :) = unit_group_trace(spike_tables{ff_sig_idx(i)}, all_flights, ...
        n_phase_bins, active_wb_thresh, kernel, sigma, dt);
end

active_mask = sum(unit_matrix_full, 2) > 0;
fixed_units = ff_sig_idx(active_mask);
n_neurons = numel(fixed_units);

fprintf('%d units in the fixed population for this analysis\n', n_neurons);


%% Flight subsampling: EV90 as a function of number of flights k

k_values = 1:F;
n_k = numel(k_values);

ev90_median = nan(n_k, 1);
ev90_se     = nan(n_k, 1);

for ki = 1:n_k

    k = k_values(ki);
    n_combs = nchoosek(F, k);

    if n_combs <= n_bootstrap
        flight_combs = nchoosek(all_flights, k);
        n_reps = n_combs;
    else
        n_reps = n_bootstrap;
    end

    ev90_reps = nan(n_reps, 1);

    for rep = 1:n_reps

        if n_combs <= n_bootstrap
            selected_flights = flight_combs(rep, :);
        else
            selected_flights = randsample(all_flights, k);
        end

        unit_matrix = zeros(n_neurons, n_phase_bins * numel(spike_tables{1}));
        for i = 1:n_neurons
            unit_matrix(i, :) = unit_group_trace(spike_tables{fixed_units(i)}, selected_flights, ...
                n_phase_bins, active_wb_thresh, kernel, sigma, dt);
        end

        ev90_reps(rep) = compute_ev90(unit_matrix);

    end

    ev90_median(ki) = median(ev90_reps, 'omitnan');
    valid = ev90_reps(~isnan(ev90_reps));
    ev90_se(ki) = iqr(valid) / 1.35 / sqrt(numel(valid)); % robust SE from IQR

    fprintf('  k=%d: %d reps, median EV90 = %.2f\n', k, n_reps, ev90_median(ki));

end


%% Fit exponential noise model: EV90(k) = trueDim + A*exp(-(k-1)/tau)

valid = ~isnan(ev90_median) & ~isnan(ev90_se) & ev90_se > 0;
k_fit  = k_values(valid)';
y_fit  = ev90_median(valid);
w      = 1 ./ (ev90_se(valid).^2);
W      = diag(w);

tau_grid = linspace(1, max(k_values)*3, 200);
best_SS = Inf;
best_tau = NaN;

for tau_i = tau_grid

    x = exp(-(k_fit - 1) / tau_i);
    X = [ones(size(x)), x];
    beta = (X' * W * X) \ (X' * W * y_fit);

    if beta(1) <= 0 || beta(2) <= 0
        continue
    end

    SS_i = sum(w .* (y_fit - (beta(1) + beta(2)*x)).^2);
    if SS_i < best_SS
        best_SS = SS_i;
        best_tau = tau_i;
    end

end

x = exp(-(k_fit - 1) / best_tau);
X = [ones(size(x)), x];
beta = (X' * W * X) \ (X' * W * y_fit);

trueDim = beta(1);
A       = beta(2);
tau     = best_tau;

pred = trueDim + A * x;
SS_res = sum(w .* (y_fit - pred).^2);
SS_tot = sum(w .* (y_fit - sum(w.*y_fit)/sum(w)).^2);
R2 = 1 - SS_res / SS_tot;

if A > 0.1 * trueDim
    k_90 = 1 + tau * log(A / (0.1 * trueDim));
else
    k_90 = 1;
end

fprintf('\ntrueDim = %.1f (%.2f normalized), tau = %.1f flights, k_90 = %.0f, R2 = %.3f\n', ...
    trueDim, trueDim/n_neurons, tau, k_90, R2);


%% Collect results

results = struct();
results.k_values    = k_values;
results.ev90_median = ev90_median;
results.ev90_se     = ev90_se;
results.n_neurons   = n_neurons;

results.trueDim      = trueDim;
results.trueDim_norm = trueDim / n_neurons;
results.A            = A;
results.tau          = tau;
results.R2           = R2;
results.k_90         = k_90;

results.parameters.n_phase_bins     = n_phase_bins;
results.parameters.sigma_ms         = sigma_ms;
results.parameters.active_wb_thresh = active_wb_thresh;
results.parameters.ff_thresh_fixed  = ff_thresh_fixed;
results.parameters.n_bootstrap      = n_bootstrap;

%% Helpers

function trace = unit_group_trace(unit_spike_tables, selected_flights, n_phase_bins, active_wb_thresh, kernel, sigma, dt)
n_groups = numel(unit_spike_tables);
trace = zeros(1, n_phase_bins * n_groups);
pad_len = ceil(5 * sigma);
for g = 1:n_groups
    st = unit_spike_tables{g};
    if ~isempty(st)
        keep = ismember(st(:,3), selected_flights);
        st = st(keep, :);
    end
    wb_spike_mat = spikes_to_wingbeat_phase_matrix(st, n_phase_bins);
    if isempty(wb_spike_mat) || size(wb_spike_mat,1) == 0
        group_mean = zeros(1, n_phase_bins);
    else
        active_ratio = sum(sum(wb_spike_mat, 2) > 0) / size(wb_spike_mat, 1);
        padded = padarray(wb_spike_mat, [0 pad_len], 'symmetric');
        convolved = conv2(double(padded), kernel, 'same');
        rate_hz = convolved(:, pad_len+1:end-pad_len) * (1000 / dt);

        if active_ratio >= active_wb_thresh
            group_mean = mean(rate_hz, 1);
        else
            group_mean = zeros(1, n_phase_bins);
        end
    end
    trace((g-1)*n_phase_bins+1 : g*n_phase_bins) = group_mean;
end
end


function ev90 = compute_ev90(unit_matrix)
active = sum(unit_matrix, 2) > 0;
m = unit_matrix(active, :);
if size(m, 1) < 2
    ev90 = NaN;
    return
end
fr_range = max(m, [], 2) - min(m, [], 2);
m_normed = m ./ (fr_range + 5);
[~, ~, latent] = pca(m_normed');
EV = latent / sum(latent) * 100;
cumEV = cumsum(EV);
ev90 = find(cumEV >= 90, 1, 'first');
if isempty(ev90)
    ev90 = numel(EV);
end
end


function [spike_mat, wb_info] = spikes_to_wingbeat_phase_matrix(spike_table, n_bins)
if isempty(spike_table)
    spike_mat = zeros(1, n_bins);
    wb_info = [];
    return
end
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