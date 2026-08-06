%% Decoding of wingbeat kinematic group from motor cortex population activity

% Multiclass linear SVM on binary population activity vector of wingbeat groups.

% INPUT DATA: 
%
%   Y       [nWingbeats x nNeurons] binary matrix.
%
%   labels  [nWingbeats x 1] integer vector.
%           labels(i) is the kinematic wingbeat group assigned to wingbeat i.
%           Labels are ordinal: consecutive integers correspond to kinematically
%           neighbouring groups. 
%

% OUTPUT
%
%   results  struct containing the cross-validated confusion matrix, the real
%            balanced and band accuracies, and their permutation null
%            distributions and p-values.
%


%% Parameters

kernel_function = 'linear';   % SVM kernel
n_folds         = 5;          % stratified cross-validation folds
n_permutations  = 100;        % label shuffles used to build the null distribution
random_seed     = 42;         % for reproducibility
k_values        = [1 2 3];    % band widths (see calculate_band_accuracy below)

rng(random_seed);


%% Data checks

labels = labels(:);

assert(size(Y,1) == numel(labels), 'Y and labels must have the same number of wingbeats.');
assert(isnumeric(labels), 'labels must be an ordinal integer vector.');

[n_wingbeats, n_neurons] = size(Y);
unique_labels = unique(labels);      % ascending, i.e. ordinal order
n_classes     = numel(unique_labels);
n_k_values    = numel(k_values);

fprintf('%d wingbeats, %d neurons, %d wingbeat groups\n', ...
    n_wingbeats, n_neurons, n_classes);

class_priors = ones(1, n_classes) / n_classes;

%% Cross-validated classification

fprintf('Cross-validating on real data...\n');

cv = cvpartition(labels, 'KFold', n_folds);

fold_predictions = cell(n_folds, 1);
fold_true_labels = cell(n_folds, 1);

for fold = 1:n_folds

    train_idx = training(cv, fold);
    test_idx  = test(cv, fold);

    svm_template = templateSVM('KernelFunction', kernel_function);
    model = fitcecoc(Y(train_idx,:), labels(train_idx), ...
        'Learners', svm_template, 'Prior', class_priors);

    fold_predictions{fold} = predict(model, Y(test_idx,:));
    fold_true_labels{fold} = labels(test_idx);

end

% Pool the held-out predictions of all folds into a single confusion matrix
all_true_labels = vertcat(fold_true_labels{:});
all_predictions = vertcat(fold_predictions{:});
overall_cm = confusionmat(all_true_labels, all_predictions, 'Order', unique_labels);

real_balanced_acc = calculate_balanced_accuracy(overall_cm);

real_band_acc = zeros(1, n_k_values);
for k_idx = 1:n_k_values
    real_band_acc(k_idx) = calculate_band_accuracy(overall_cm, k_values(k_idx));
end

fprintf('  Balanced accuracy: %.4f\n', real_balanced_acc);
for k_idx = 1:n_k_values
    fprintf('  Band accuracy (k=%d): %.4f\n', k_values(k_idx), real_band_acc(k_idx));
end


%% Permutation null

fprintf('Running %d label permutations...\n', n_permutations);

null_balanced_acc = zeros(n_permutations, 1);
null_band_acc     = zeros(n_permutations, n_k_values);

for iter = 1:n_permutations

    if mod(iter, 10) == 0
        fprintf('  permutation %d/%d\n', iter, n_permutations);
    end

    % Shuffle the group labels across wingbeats, leaving the neural data intact
    shuffled_labels = labels(randperm(n_wingbeats));

    cv_shuffled = cvpartition(shuffled_labels, 'KFold', n_folds);

    shuffled_predictions = cell(n_folds, 1);
    shuffled_true_labels = cell(n_folds, 1);

    for fold = 1:n_folds

        train_idx = training(cv_shuffled, fold);
        test_idx  = test(cv_shuffled, fold);

        svm_template = templateSVM('KernelFunction', kernel_function);
        model = fitcecoc(Y(train_idx,:), shuffled_labels(train_idx), ...
            'Learners', svm_template, 'Prior', class_priors);

        shuffled_predictions{fold} = predict(model, Y(test_idx,:));
        shuffled_true_labels{fold} = shuffled_labels(test_idx);

    end

    cm_shuffled = confusionmat(vertcat(shuffled_true_labels{:}), ...
        vertcat(shuffled_predictions{:}), 'Order', unique_labels);

    null_balanced_acc(iter) = calculate_balanced_accuracy(cm_shuffled);
    for k_idx = 1:n_k_values
        null_band_acc(iter, k_idx) = calculate_band_accuracy(cm_shuffled, k_values(k_idx));
    end

end


%% Permutation p-values
% Fraction of shuffles reaching the real value, with the real value itself
% included in the count. p is therefore bounded below by 1/(n_permutations+1).

p_value_balanced_acc = (1 + sum(null_balanced_acc >= real_balanced_acc)) / (n_permutations + 1);

p_value_band_acc = zeros(1, n_k_values);
for k_idx = 1:n_k_values
    p_value_band_acc(k_idx) = ...
        (1 + sum(null_band_acc(:,k_idx) >= real_band_acc(k_idx))) / (n_permutations + 1);
end

fprintf('\nBalanced accuracy: real %.4f, null %.4f +/- %.4f, p = %.4f\n', ...
    real_balanced_acc, mean(null_balanced_acc), std(null_balanced_acc), p_value_balanced_acc);
for k_idx = 1:n_k_values
    fprintf('Band accuracy (k=%d): real %.4f, null %.4f +/- %.4f, p = %.4f\n', ...
        k_values(k_idx), real_band_acc(k_idx), ...
        mean(null_band_acc(:,k_idx)), std(null_band_acc(:,k_idx)), p_value_band_acc(k_idx));
end


%% Collect results

results = struct();
results.confusion_matrix               = overall_cm;
results.class_labels                   = unique_labels;
results.real_balanced_acc              = real_balanced_acc;
results.real_band_acc                  = real_band_acc;
results.null_distribution_balanced_acc = null_balanced_acc;
results.null_distribution_band_acc     = null_band_acc;
results.p_value_balanced_acc           = p_value_balanced_acc;
results.p_value_band_acc               = p_value_band_acc;
results.parameters.kernel_function     = kernel_function;
results.parameters.n_folds             = n_folds;
results.parameters.n_permutations      = n_permutations;
results.parameters.random_seed         = random_seed;
results.parameters.k_values            = k_values;

%% Helpers

function balanced_acc = calculate_balanced_accuracy(cm)
per_class_recall = diag(cm) ./ sum(cm, 2);
per_class_recall(isnan(per_class_recall)) = 0;
balanced_acc = mean(per_class_recall);
end


function band_acc = calculate_band_accuracy(cm, k)
n_classes = size(cm, 1);
[row_idx, col_idx] = ndgrid(1:n_classes, 1:n_classes);
band_mask = abs(row_idx - col_idx) <= k;
band_acc = sum(cm(band_mask)) / sum(cm(:));
end