%% Cross-path decoding of wingbeat phase from motor cortex population activity
%
% A linear decoder is trained by ordinary least squares to predict the
% sine and cosine of wingbeat phase from the population activity of one
% flight path, then tested on a kinematically distinct path from the same
% session (and vice versa). 
%
%
% NOTE: cross-path prediction is scored after realigning the predicted sine 
% and cosine components to the delay that maximizes their correlation with
% the true signal. 


% INPUT
%
%   X1, X2   [nUnits x nTimeBins] population activity matrices for path 1
%            and path 2 of the same session
%
%
% OUTPUT
%
%   results  struct with the number of units used and the self (within-path)
%            and cross-path R^2 for the sine and cosine phase components in
%            both directions, together with cross-path R^2 normalized to
%            the self R^2 noise ceiling.
%


%% Parameters

PhaseRes       = 25;          % phase bins per wingbeat cycle
RVL_th         = 0.1;         % minimum Rayleigh vector length for phase tuning
active_th      = 0.5;         % minimum fraction of active wingbeats
edge_trim      = 3 * PhaseRes; % bins trimmed from each end of every path


%% Trim flight-edge bins

X1_raw = X1(:, edge_trim+1 : end-edge_trim);
X2_raw = X2(:, edge_trim+1 : end-edge_trim);


%% Build true phase (sine/cosine) vectors

y1 = make_phase_vector(X1_raw, PhaseRes);
y2 = make_phase_vector(X2_raw, PhaseRes);


%% Select phase-tuned, consistently active units

[R1, active1] = phase_tuning_strength(X1_raw, PhaseRes);
[R2, active2] = phase_tuning_strength(X2_raw, PhaseRes);

invalid = isnan(R1) | isnan(R2);
R1(invalid) = 0;
R2(invalid) = 0;

valid = (R1 >= RVL_th | R2 >= RVL_th) & active1 > active_th & active2 > active_th;
n_valid_units = nnz(valid);

fprintf('%d units used for decoding\n', n_valid_units);


%% Normalize activity (by unit SD) and fit OLS decoders

X1_norm = normalize(X1_raw(valid, :), 2, 'scale');
X2_norm = normalize(X2_raw(valid, :), 2, 'scale');

b1 = X1_norm' \ y1;   % trained on path 1
b2 = X2_norm' \ y2;   % trained on path 2


%% Self (within-path) prediction: noise ceiling, no realignment

[R2_sin_1self, R2_cos_1self] = evaluate_prediction(X1_norm, b1, y1, PhaseRes, false);
[R2_sin_2self, R2_cos_2self] = evaluate_prediction(X2_norm, b2, y2, PhaseRes, false);


%% Cross-path prediction, with per-component delay realignment

[R2_sin_1to2, R2_cos_1to2] = evaluate_prediction(X2_norm, b1, y2, PhaseRes, true);
[R2_sin_2to1, R2_cos_2to1] = evaluate_prediction(X1_norm, b2, y1, PhaseRes, true);


%% Collect results

results = struct();
results.n_valid_units = n_valid_units;

results.R2_sin_self_path1 = R2_sin_1self;
results.R2_cos_self_path1 = R2_cos_1self;
results.R2_sin_self_path2 = R2_sin_2self;
results.R2_cos_self_path2 = R2_cos_2self;

results.R2_sin_path1to2 = R2_sin_1to2;
results.R2_cos_path1to2 = R2_cos_1to2;
results.R2_sin_path2to1 = R2_sin_2to1;
results.R2_cos_path2to1 = R2_cos_2to1;

results.R2_sin_rel_path1to2 = R2_sin_1to2 / R2_sin_1self;
results.R2_cos_rel_path1to2 = R2_cos_1to2 / R2_cos_1self;
results.R2_sin_rel_path2to1 = R2_sin_2to1 / R2_sin_2self;
results.R2_cos_rel_path2to1 = R2_cos_2to1 / R2_cos_2self;

results.parameters.PhaseRes  = PhaseRes;
results.parameters.RVL_th    = RVL_th;
results.parameters.active_th = active_th;

%% Local functions

function y = make_phase_vector(X, PhaseRes)
t = size(X, 2);
n_wingbeats = t / PhaseRes;
assert(mod(t, PhaseRes) == 0, 'PhaseRes does not match the number of time bins in X');
phase = linspace(0, 2*pi*n_wingbeats, t);
y = [sin(phase)', cos(phase)'];
end


function [R, active_fraction] = phase_tuning_strength(X, PhaseRes)
n_bins = size(X, 2);
n_wingbeats = n_bins / PhaseRes;
phase = repmat(linspace(0, 2*pi, PhaseRes+1), 1, n_wingbeats);
phase = phase(1:n_bins);
R = abs(X * exp(1i * phase)') ./ sum(X, 2);
spikes_per_wb = reshape(sum(reshape(X', PhaseRes, []), 1), n_wingbeats, []);
active_fraction = sum(spikes_per_wb' > 0, 2) / n_wingbeats;
end


function delay = find_best_delay(pred, true_sig, max_lag)
[xc, lags] = xcorr(true_sig, pred, max_lag, 'coeff');
[~, idx] = max(xc);
delay = lags(idx);
end


function [R2_sin, R2_cos] = evaluate_prediction(X_test, b, y_true, PhaseRes, align)
y_pred = smoothdata(X_test' * b, 1, 'gaussian', 3);
if align
    delay_sin = find_best_delay(y_pred(:,1), y_true(:,1), PhaseRes);
    delay_cos = find_best_delay(y_pred(:,2), y_true(:,2), PhaseRes);
    sin_pred = circshift(y_pred(:,1), delay_sin);
    cos_pred = circshift(y_pred(:,2), delay_cos);
else
    sin_pred = y_pred(:,1);
    cos_pred = y_pred(:,2);
end
R2_sin = 1 - sum((y_true(:,1) - sin_pred).^2) / sum((y_true(:,1) - mean(y_true(:,1))).^2);
R2_cos = 1 - sum((y_true(:,2) - cos_pred).^2) / sum((y_true(:,2) - mean(y_true(:,2))).^2);
end