%% Decay of population activity pattern similarity across wingbeats
%
% For each flight, we compute the cosine similarity between the
% mean-centered population activity vector at each wingbeat and every
% other wingbeat in the same flight, then average similarity as a
% function of wingbeat lag (the number of wingbeats apart). This yields
% one similarity-vs-lag curve per flight; the reported curve is the
% mean +/- spread of these curves across flights.
%


% INPUTS
%
%   M         [nUnits x nWingbeats] matrix of spike counts per wingbeat.
%
%   flight_id [nWingbeats x 1] vector giving the flight each wingbeat
%             belongs to.
%
%   wb_num    [nWingbeats x 1] vector giving each wingbeat's position
%             within its flight, used to order wingbeats correctly
%             within a flight.
%
%
%
% OUTPUT
%
%   results  struct with the per-flight similarity-vs-lag curves and
%            their mean and standard deviation across flights.


%% Parameters

active_thresh = 0.9;   % units active on more than this fraction of wingbeats are excluded


%% Exclude near-always-active units and mean-center

active_fraction = sum(M > 0, 2) / size(M, 2);
M = M(active_fraction <= active_thresh, :);
M = M - mean(M, 2);


%% Per-flight similarity-vs-lag curves

unique_flights = unique(flight_id);
n_flights = numel(unique_flights);
flight_lengths = arrayfun(@(f) sum(flight_id == f), unique_flights);

if min(flight_lengths) < 0.5 * median(flight_lengths)
    max_lag = floor(prctile(flight_lengths, 25)) - 1;
else
    max_lag = min(flight_lengths) - 1;
end
lags = 0:max_lag;

decay_curves = nan(n_flights, numel(lags));

for i = 1:n_flights

    cols = find(flight_id == unique_flights(i));
    [~, order] = sort(wb_num(cols));
    M_flight = M(:, cols(order));
    n_wb = size(M_flight, 2);

    for lag = lags

        if lag >= n_wb
            continue
        end

        sims = nan(n_wb - lag, 1);
        for j = 1:(n_wb - lag)
            sims(j) = cosine_similarity(M_flight(:, j), M_flight(:, j + lag));
        end

        decay_curves(i, lag + 1) = mean(sims, 'omitnan');

    end

end


%% Collect results

results = struct();
results.lags               = lags;
results.decay_curves        = decay_curves;   % flights x lags
results.mean_decay          = mean(decay_curves, 1, 'omitnan');
results.std_decay           = std(decay_curves, 0, 1, 'omitnan');
results.parameters.active_thresh = active_thresh;

% save('similarity_decay_results.mat', 'results');


%% Helpers

function sim = cosine_similarity(v1, v2)

norm1 = sqrt(sum(v1.^2));
norm2 = sqrt(sum(v2.^2));

if norm1 == 0 || norm2 == 0
    sim = nan;
else
    sim = sum(v1 .* v2) / (norm1 * norm2);
end

end