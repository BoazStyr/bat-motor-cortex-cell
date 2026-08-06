%% Poisson GLM prediction of single-unit spike counts from kinematic features
%
% For each unit, we predict spike counts per wingbeat from a set of
% kinematic features using a Poisson GLM with a log link. Features are
% first pruned for multicollinearity, then elastic net regularization is
% used to select a sparse subset of predictive features, and cross-validated
% performance is assessed on that subset with an unregularized refit. For
% each unit we also compute a normalized participation ratio, which
% summarizes whether the selected features contribute comparably to the
% fit or whether the fit is dominated by one or a few features.
%
%
% INPUTS
%
%   X_all   1 x nUnits cell array. X_all{n} is an [N x p] matrix of kinematic
%           features for unit n, one row per wingbeat
%
%   y_all   1 x nUnits cell array. y_all{n} is an [N x 1] vector of spike
%           counts per wingbeat for unit n, aligned row-for-row with X_all{n}.
%
%
% OUTPUT
%
%   results  struct array, one entry per unit, with the cross-validated
%            pseudo-R², number of selected features, and normalized
%            participation ratio.
%
%

%% Parameters

corr_thresh   = 0.9;   % pairwise |r| threshold for collinearity pruning
vif_thresh    = 5;     % variance inflation factor threshold
min_features  = 5;     % floor on the number of features kept after pruning
enet_alpha    = 0.5;   % elastic net mixing parameter (0.5 = equal L1/L2)
k_folds       = 5;     % cross-validation folds
link          = 'log';
random_seed   = 42;

rng(random_seed);


%% Fit each unit

n_units = numel(X_all);
results = struct('cv_pseudo_R2', {}, 'n_selected_features', {}, 'participation_ratio', {});

for n = 1:n_units

    X = double(X_all{n});
    y = double(y_all{n});

    %% Prune collinear features
    pruned = prune_collinearity(X, corr_thresh, vif_thresh, min_features);
    X = pruned.X_reduced;

    %% Elastic net feature selection (lambda chosen by 5-fold CV, 1 SE rule)
    [B, fit_info] = lassoglm(X, y, 'poisson', ...
        'Alpha', enet_alpha, 'CV', k_folds, 'Link', link);

    coefs = B(:, fit_info.Index1SE);
    selected_features = find(coefs ~= 0);

    if isempty(selected_features)
        continue
    end

    %% Cross-validated pseudo-R^2 on the selected features
    N = size(X, 1);
    cv = cvpartition(N, 'KFold', k_folds);
    pseudo_R2_folds = zeros(k_folds, 1);

    for k = 1:k_folds

        train_idx = training(cv, k);
        test_idx  = test(cv, k);

        mdl_train = fitglm(X(train_idx, selected_features), y(train_idx), ...
            'Distribution', 'poisson', 'Link', link);

        y_pred = predict(mdl_train, X(test_idx, selected_features));
        y_test = y(test_idx);

        deviance_model = poisson_deviance(y_test, y_pred);
        deviance_null  = poisson_deviance(y_test, mean(y(train_idx)));

        pseudo_R2_folds(k) = 1 - (deviance_model / deviance_null);

    end

    cv_pseudo_R2 = mean(pseudo_R2_folds);

    if cv_pseudo_R2 < 0
        continue
    end

    %% Unregularized refit on the selected features, for the participation ratio
    final_mdl = fitglm(X(:, selected_features), y, 'Distribution', 'poisson', 'Link', link);
    final_coefs = final_mdl.Coefficients.Estimate(2:end); % exclude intercept

    %% Store
    results(end+1).cv_pseudo_R2         = cv_pseudo_R2; %#ok<SAGROW>
    results(end).n_selected_features    = numel(selected_features);
    results(end).participation_ratio    = participation_ratio(final_coefs);

end

%% Helpers

function dev = poisson_deviance(y_true, y_pred)
y_pred = max(y_pred, 1e-10) .* ones(size(y_true));
dev = 0;
nz = y_true > 0;
dev = dev + 2 * sum(y_true(nz) .* log(y_true(nz) ./ y_pred(nz)) - (y_true(nz) - y_pred(nz)));
dev = dev + 2 * sum(y_pred(~nz));
end


function pr = participation_ratio(w)
k = numel(w);
pr = (sum(abs(w))^2 / sum(w.^2)) / k;
end


function out = prune_collinearity(X, corr_thresh, vif_thresh, min_keep)
P = size(X, 2);
% Step 1: pairwise correlation pruning
C = corr(X);
C(1:P+1:end) = 0;
mean_abs_corr = mean(abs(C), 2, 'omitnan');

keep = true(1, P);
while true
    idx = find(keep);
    Ck = abs(C(idx, idx));
    Ck(1:numel(idx)+1:end) = 0;
    [max_val, max_pos] = max(Ck(:));
    if isempty(max_val) || max_val < corr_thresh || nnz(keep) <= min_keep
        break
    end
    [r, c] = ind2sub(size(Ck), max_pos);
    pair = [idx(r), idx(c)];
    [~, drop_which] = max(mean_abs_corr(pair));
    keep(pair(drop_which)) = false;
end

% Step 2: VIF pruning on the remaining features
while true
    idx = find(keep);
    if numel(idx) <= min_keep
        break
    end
    vif = compute_vifs(X(:, idx));
    [max_vif, loc] = max(vif);
    if ~isfinite(max_vif) || max_vif <= vif_thresh
        break
    end
    keep(idx(loc)) = false;
end

out.X_reduced = X(:, keep);
out.keepIdx   = find(keep);

end


function vif = compute_vifs(X)
P = size(X, 2);
vif = nan(P, 1);
if P <= 1
    vif(:) = 1;
    return
end

for j = 1:P
    y_j = X(:, j);
    X_others = [ones(size(X,1), 1), X(:, setdiff(1:P, j))];
    b = regress(y_j, X_others);
    ss_res = sum((X_others * b - mean(y_j)).^2);
    ss_tot = sum((y_j - mean(y_j)).^2);
    if ss_tot == 0
        vif(j) = Inf;
    else
        r2 = min(max(ss_res / ss_tot, 0), 0.999999);
        vif(j) = 1 / (1 - r2);
    end
end
end