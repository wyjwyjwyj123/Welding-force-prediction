%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%  更稳的 PIGNN 训练脚本（Adam + Huber + Cosine LR + β warmup + per-leg head）
%  需要：trainset_4-1-1.mat, testset_4-1-2.mat 位于当前工作目录
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear; clc; close all;

%% ============== 线程设置（开头限制，结尾恢复） ==============
lastNumThreads = maxNumCompThreads;    % 获取当前最大线程数
warning('off','MATLAB:maxNumCompThreads:Deprecated');
maxNumCompThreads(20);                 % 可按机器调整，如 15/20

%% ======================= 数据加载与预处理 =======================
T = load('trainset_4-1-1.mat');
S = load('testset_4-1-2.mat');

% 训练集
Xtr       = T.Xtr;           % (N×15)
Tao_Un    = T.Tao_Un;        % (N×3)
Tao_L     = T.Tao_L;         % (N×3)
Tao_FDD   = T.Tao_FDD;       % (N×3)
Tao_FFDD  = T.Tao_FFDD;      % (N×3)

% 测试集
Xtr_test     = S.Xtr_test;     
Tao_Un_test  = S.Tao_Un_test;  
Tao_L_test   = S.Tao_L_test;   
Tao_FDD_test = S.Tao_FDD_test; 
Tao_FFDD_test= S.Tao_FFDD_test;
Tao_d_test   = S.Tao_d_test;   

% 标准化
muX  = mean(Xtr, 1);
sigX = std(Xtr, 0, 1); sigX(sigX==0)=1;
Xtr_n = (Xtr - muX) ./ sigX;
Xte_n = (Xtr_test - muX) ./ sigX;

muY  = mean(Tao_Un, 1);
sigY = std(Tao_Un, 0, 1); sigY(sigY==0)=1;
Ytr_n = (Tao_Un - muY) ./ sigY;      % 监督目标（标准化域）

muL  = mean(Tao_L, 1);
sigL = std(Tao_L, 0, 1); sigL(sigL==0)=1;

%% ======================= 模型结构超参 =======================
num_nodes   = 3;         % 三条腿
in_per_node = 5;         % 每腿 5 维
H1 = 48; H2 = 24;        % 轻微增宽
rng(2025);
model0 = build_model_perleg_head(in_per_node, H1, H2, num_nodes); % 共享隐藏层 + 逐腿输出头（per-leg head）

%% ======================= 训练/验证划分（用于早停） =======================
N = size(Xtr_n,1);
idx_all = (1:N)'; idx_all = idx_all(randperm(N));
val_ratio = 0.1; nval = max(1, round(val_ratio*N));
val_idx = idx_all(1:nval);
trn_idx = idx_all(nval+1:end);

Xtr_trn = Xtr_n(trn_idx,:);   Xtr_val = Xtr_n(val_idx,:);
Ytrn_trn= Ytr_n(trn_idx,:);   Ytrn_val= Ytr_n(val_idx,:);
FFDD_trn= Tao_FFDD(trn_idx,:); FFDD_val= Tao_FFDD(val_idx,:);
L_trn   = Tao_L(trn_idx,:);     L_val   = Tao_L(val_idx,:);
Un_val_real = Tao_Un(val_idx,:); % 验证时用真实域 RMSE

%% ======================= 训练器配置（通用） =======================
cfg.lr_init    = 1e-3;     % 初始学习率
cfg.lr_min     = 1e-6;     % 余弦退火最低学习率
cfg.epochs_A   = 300;      % A 阶段训练轮数
cfg.epochs_B   = 300;      % B 阶段训练轮数
cfg.batch      = 2048;     % 小批量
cfg.beta1      = 0.9;      % Adam
cfg.beta2      = 0.999;
cfg.eps        = 1e-8;
cfg.gradClip   = 3.0;      % 梯度裁剪
cfg.patience   = 30;       % 早停耐心

% 损失系数
alpha          = 1.0;
lambdaW        = 1e-5;
lambdaSmooth   = 1e-6;     % 稍弱平滑正则
huber_delta    = 1.0;      % Huber 损失阈（标准化域）

%% ======================= 阶段 A：无约束（β=0） =======================
betaA = 0.0;
modelA = train_with_adam_cosine( ...
    model0, Xtr_trn, Ytrn_trn, muY, sigY, FFDD_trn, L_trn, muL, sigL, ...
    Xtr_val, Un_val_real, ...
    alpha, betaA, lambdaW, lambdaSmooth, huber_delta, ...
    cfg.epochs_A, cfg.batch, cfg.lr_init, cfg.lr_min, cfg.beta1, cfg.beta2, cfg.eps, cfg.gradClip, cfg.patience, ...
    'A' );

%% ======================= 阶段 B：有约束（β warm-up → 0.1） =======================
betaTarget   = 0.1;                         % 目标 β
warmup_ratio = 0.7;                         % 前 70% 轮 warm-up
modelB = train_with_adam_cosine_warmup( ...
    modelA, Xtr_trn, Ytrn_trn, muY, sigY, FFDD_trn, L_trn, muL, sigL, ...
    Xtr_val, Un_val_real, ...
    alpha, betaTarget, warmup_ratio, lambdaW, lambdaSmooth, huber_delta, ...
    cfg.epochs_B, cfg.batch, cfg.lr_init, cfg.lr_min, cfg.beta1, cfg.beta2, cfg.eps, cfg.gradClip, cfg.patience, ...
    'B' );

%% ======================= 测试集评估 =======================
% B（有约束）
[Yn_te_B, ~]  = forward_perleg(modelB, Xte_n, num_nodes);
est_un_test_B = Yn_te_B .* sigY + muY;
tau_out_pred_B= Tao_FDD_test + Tao_L_test + est_un_test_B;
tau_out_gt    = Tao_d_test;
rmse_un_overall_B  = sqrt(mean((est_un_test_B - Tao_Un_test).^2, 'all'));
rmse_out_overall_B = sqrt(mean((tau_out_pred_B - tau_out_gt).^2, 'all'));

% A（无约束）
[Yn_te_A, ~]  = forward_perleg(modelA, Xte_n, num_nodes);
est_un_test_A = Yn_te_A .* sigY + muY;
tau_out_pred_A= Tao_FDD_test + Tao_L_test + est_un_test_A;
rmse_un_overall_A  = sqrt(mean((est_un_test_A - Tao_Un_test).^2, 'all'));
rmse_out_overall_A = sqrt(mean((tau_out_pred_A - tau_out_gt).^2, 'all'));

%% ======================= Poly / SVR / MLP 基线（维持原实现） =======================
% Poly
deg = 3;
est_un_test_poly = zeros(size(Tao_Un_test));
for leg = 1:num_nodes
    cols = (leg-1)*in_per_node + (1:in_per_node);
    X_leg_tr = Xtr_n(:, cols);
    X_leg_te = Xte_n(:, cols);
    Phi_tr   = poly_expand_nd(X_leg_tr, deg);
    Phi_te   = poly_expand_nd(X_leg_te, deg);
    y_tr_leg_n = (Tao_Un(:, leg) - muY(leg)) / sigY(leg);
    lambda = 1e-3;
    w_poly = (Phi_tr' * Phi_tr + lambda * eye(size(Phi_tr,2))) \ (Phi_tr' * y_tr_leg_n);
    y_hat_leg_n = Phi_te * w_poly;
    est_un_test_poly(:, leg) = y_hat_leg_n * sigY(leg) + muY(leg);
end
tau_out_pred_poly= Tao_FDD_test + Tao_L_test + est_un_test_poly;
rmse_un_overall_poly  = sqrt(mean((est_un_test_poly - Tao_Un_test).^2, 'all'));
rmse_out_overall_poly = sqrt(mean((tau_out_pred_poly - tau_out_gt).^2, 'all'));

% SVR
est_un_test_svr = zeros(size(Tao_Un_test));
for leg = 1:num_nodes
    cols = (leg-1)*in_per_node + (1:in_per_node);
    X_tr_leg = Xtr_n(:, cols);
    X_te_leg = Xte_n(:, cols);
    y_tr_leg_n = (Tao_Un(:, leg) - muY(leg)) / sigY(leg);
    svr_model = fitrsvm(X_tr_leg, y_tr_leg_n, ...
                        'KernelFunction', 'gaussian', ...
                        'KernelScale', 'auto', ...
                        'Standardize', false, ...
                        'Epsilon', 0.01);
    y_hat_leg_n = predict(svr_model, X_te_leg);
    est_un_test_svr(:, leg) = y_hat_leg_n * sigY(leg) + muY(leg);
end
tau_out_pred_svr = Tao_FDD_test + Tao_L_test + est_un_test_svr;
rmse_un_overall_svr  = sqrt(mean((est_un_test_svr - Tao_Un_test).^2, 'all'));
rmse_out_overall_svr = sqrt(mean((tau_out_pred_svr - tau_out_gt).^2, 'all'));

% MLP
est_un_test_mlp = zeros(size(Tao_Un_test));
for leg = 1:num_nodes
    cols = (leg-1)*in_per_node + (1:in_per_node);
    X_leg_tr = Xtr_n(:, cols).';
    X_leg_te = Xte_n(:, cols).';
    y_tr_leg_n = ((Tao_Un(:, leg) - muY(leg)) / sigY(leg)).';
    net = fitnet([H1, H2]); 
    net.divideFcn = 'dividetrain';
    net.inputs{1}.processFcns = {};
    net.outputs{1}.processFcns = {};
    net.trainParam.showWindow = false;
    net = train(net, X_leg_tr, y_tr_leg_n);
    y_hat_leg_n = net(X_leg_te).';
    est_un_test_mlp(:, leg) = y_hat_leg_n .* sigY(leg) + muY(leg);
end
tau_out_pred_mlp = Tao_FDD_test + Tao_L_test + est_un_test_mlp;
rmse_un_overall_mlp  = sqrt(mean((est_un_test_mlp - Tao_Un_test).^2, 'all'));
rmse_out_overall_mlp = sqrt(mean((tau_out_pred_mlp - tau_out_gt).^2, 'all'));

%% ======================= 汇总对比与打印 =======================
method_names = {'PIGNN','PIGNN\_no\_const','Poly','MLP','SVR'};
rmse_un_methods  = [rmse_un_overall_B, rmse_un_overall_A, rmse_un_overall_poly, rmse_un_overall_mlp, rmse_un_overall_svr];
rmse_out_methods = [rmse_out_overall_B, rmse_out_overall_A, rmse_out_overall_poly, rmse_out_overall_mlp, rmse_out_overall_svr];

figure; bar([rmse_un_methods; rmse_out_methods].');
set(gca,'XTickLabel',method_names,'FontSize',10);
ylabel('RMSE'); title('各方法在测试集上的未知力矩 / 输出力矩 RMSE 比较');
legend({'未知力矩 RMSE','输出力矩 RMSE'},'Location','northwest'); grid on;

fprintf('\n=== 各方法总体 RMSE ===\n');
for i = 1:length(method_names)
    fprintf('%s | Un overall = %.6f, Tau overall = %.6f\n', ...
            method_names{i}, rmse_un_methods(i), rmse_out_methods(i));
end

%% ============== 恢复线程设置 ==============
maxNumCompThreads(lastNumThreads);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% ======================= 函数区 =======================

function model = build_model_perleg_head(in_per_node, H1, H2, num_nodes)
% 共享隐藏层（W1,b1,W2,b2） + 逐腿输出头（Wlin(:,leg), blin(leg), Wskip(:,leg), bskip(leg)）
    model.in = in_per_node; model.H1 = H1; model.H2 = H2; model.num_nodes = num_nodes;
    model.W1    = randn(in_per_node, H1) * sqrt(2/in_per_node);
    model.b1    = zeros(1, H1);
    model.W2    = randn(H1, H2) * sqrt(2/H1);
    model.b2    = zeros(1, H2);
    model.Wlin  = randn(H2, num_nodes) * sqrt(2/H2);
    model.blin  = zeros(1, num_nodes);
    model.Wskip = 0.01 * randn(in_per_node, num_nodes);
    model.bskip = zeros(1, num_nodes);
end

function [Yn, caches] = forward_perleg(model, Xn, num_nodes)
% 前向传播：GELU 激活 + per-leg 输出头
    N = size(Xn,1); ipn = model.in;
    Yn = zeros(N, num_nodes);
    caches = cell(1, num_nodes);
    for leg = 1:num_nodes
        cols = (leg-1)*ipn + (1:ipn);
        x = Xn(:, cols);               % N×ipn
        z1 = x*model.W1 + repmat(model.b1, N,1);
        a1 = gelu(z1);
        z2 = a1*model.W2 + repmat(model.b2, N,1);
        a2 = gelu(z2);
        y_mlp = a2*model.Wlin(:,leg) + model.blin(leg);
        y_skip= x*model.Wskip(:,leg) + model.bskip(leg);
        Yn(:,leg) = y_mlp + y_skip;
        caches{leg} = struct('x',x,'z1',z1,'a1',a1,'z2',z2,'a2',a2);
    end
end

function [loss, g] = loss_and_grad_perleg(model, Xn, Ytr_n, muY, sigY, Tao_FFDD, Tao_L, muL, sigL, ...
                                          alpha, beta, lambdaW, lambdaSmooth, huber_delta)
% 前向 + 反向（监督项为 Huber；物理项为 MSE；含时间平滑与L2正则）
    num_nodes = model.num_nodes; ipn = model.in;  N = size(Xn,1);

    % ---------- 前向 ----------
    z1 = cell(1,num_nodes); a1 = cell(1,num_nodes);
    z2 = cell(1,num_nodes); a2 = cell(1,num_nodes);
    Yn = zeros(N, num_nodes);

    for leg = 1:num_nodes
        cols = (leg-1)*ipn + (1:ipn);
        x = Xn(:, cols);                     % N×ipn
        z1{leg} = x*model.W1 + repmat(model.b1, N,1);
        a1{leg} = gelu(z1{leg});
        z2{leg} = a1{leg}*model.W2 + repmat(model.b2, N,1);
        a2{leg} = gelu(z2{leg});
        y_mlp   = a2{leg}*model.Wlin(:,leg) + model.blin(leg);
        y_skip  = x*model.Wskip(:,leg) + model.bskip(leg);
        Yn(:,leg) = y_mlp + y_skip;
    end

    % 监督项（Huber, 标准化域）
    [loss_un, dYn_un] = huber_loss_and_grad(Yn - Ytr_n, huber_delta);
    loss_un = alpha * mean(loss_un,'all');
    dYn = alpha * dYn_un / numel(dYn_un);  % 归一化到均值

    % 物理一致性项
    Un_real = Yn .* sigY + muY;           
    L_est   = Tao_FFDD - Un_real;         
    L_err_n = (L_est - Tao_L) ./ repmat(sigL, size(L_est,1), 1);
    loss_L  = beta * mean(L_err_n.^2, 'all');
    if beta>0
        scale = - (sigY ./ sigL);               % 1×num_nodes
        dL = (2/numel(L_err_n)) * beta * L_err_n; 
        dYn = dYn + dL .* scale;                % 对 Yn 的梯度
    end

    % 时间平滑（标准化域）
    if N >= 2 && lambdaSmooth>0
        dY = diff(Yn,1,1);
        loss_smooth = lambdaSmooth * mean(dY.^2, 'all');
        D = zeros(size(Yn));
        D(1:end-1,:) = D(1:end-1,:) - 2*(Yn(2:end,:)-Yn(1:end-1,:));
        D(2:end,:)   = D(2:end,:)   + 2*(Yn(2:end,:)-Yn(1:end-1,:));
        dYn = dYn + lambdaSmooth * ( D / numel(dY) );
    else
        loss_smooth = 0;
    end

    % 权重正则
    regW = norm(model.W1,'fro')^2 + norm(model.W2,'fro')^2 + ...
           norm(model.Wlin,'fro')^2 + norm(model.Wskip,'fro')^2;
    loss_reg = lambdaW * regW;

    loss = loss_un + loss_L + loss_smooth + loss_reg;

    % ---------- 反向（GELU 的导数） ----------
    g = zeros_like_model(model);
    for leg = 1:num_nodes
        cols = (leg-1)*ipn + (1:ipn);
        x  = Xn(:, cols);               
        dz = dYn(:,leg);                

        % Yn = y_mlp + y_skip
        dy_mlp  = dz;
        dy_skip = dz;

        % y_skip
        g.Wskip(:,leg) = g.Wskip(:,leg) + x.' * dy_skip;  
        g.bskip(leg)   = g.bskip(leg)   + sum(dy_skip,1);

        % y_mlp
        g.Wlin(:,leg) = g.Wlin(:,leg) + a2{leg}.' * dy_mlp; 
        g.blin(leg)   = g.blin(leg)   + sum(dy_mlp,1);

        % 传到 a2
        da2 = dy_mlp * (model.Wlin(:,leg).');      
        dz2 = da2 .* dgelu(z2{leg});               % GELU'

        % z2 = a1*W2 + b2
        g.W2 = g.W2 + a1{leg}.' * dz2;             
        g.b2 = g.b2 + sum(dz2,1);

        % 传到 a1
        da1 = dz2 * (model.W2.');                  
        dz1 = da1 .* dgelu(z1{leg});               % GELU'

        % z1 = x*W1 + b1
        g.W1 = g.W1 + x.' * dz1;                   
        g.b1 = g.b1 + sum(dz1,1);
    end

    % 正则化梯度
    g.W1   = g.W1   + 2*lambdaW*model.W1;
    g.W2   = g.W2   + 2*lambdaW*model.W2;
    g.Wlin = g.Wlin + 2*lambdaW*model.Wlin;
    g.Wskip= g.Wskip+ 2*lambdaW*model.Wskip;
end

function model = train_with_adam_cosine(model0, Xtr, Ytr_n, muY, sigY, FFDD, L, muL, sigL, ...
                                        Xval, Un_val_real, ...
                                        alpha, beta, lambdaW, lambdaSmooth, huber_delta, ...
                                        epochs, batch, lr_init, lr_min, beta1, beta2, eps, gradClip, patience, tag)
% 固定 beta 的阶段（A）：Adam + 余弦退火 + 早停
    model = model0; best = model; best_rmse = inf; bad = 0;
    mom   = adam_init_moments(model);
    N = size(Xtr,1); idx_all=(1:N)'; t=0;

    for ep = 1:epochs
        lr = cosine_lr(lr_init, lr_min, ep, epochs);
        idx = idx_all(randperm(N));
        for s=1:batch:N
            e=min(s+batch-1,N); idb=idx(s:e);
            [loss, g] = loss_and_grad_perleg(model, Xtr(idb,:), Ytr_n(idb,:), muY, sigY, ...
                                             FFDD(idb,:), L(idb,:), muL, sigL, ...
                                             alpha, beta, lambdaW, lambdaSmooth, huber_delta);
            g = grad_clip_all(g, gradClip);
            t=t+1; [model, mom] = adam_step(model, g, mom, t, lr, beta1, beta2, eps);
        end
        rmse_val = val_rmse_un(model, Xval, Un_val_real, muY, sigY);
        if rmse_val < best_rmse - 1e-9, best_rmse=rmse_val; best=model; bad=0;
        else, bad=bad+1; end

        if mod(ep,20)==0 || ep==1
            fprintf('[%s] ep %d/%d | beta=%.3f | val RMSE=%.6f | lr=%.2e\n', tag, ep, epochs, beta, rmse_val, lr);
        end
        if bad >= patience
            fprintf('[%s] early stop @ epoch=%d | best val RMSE=%.6f\n', tag, ep, best_rmse);
            break;
        end
    end
    model = best;
end

function model = train_with_adam_cosine_warmup(model0, Xtr, Ytr_n, muY, sigY, FFDD, L, muL, sigL, ...
                                               Xval, Un_val_real, ...
                                               alpha, betaTarget, warmup_ratio, lambdaW, lambdaSmooth, huber_delta, ...
                                               epochs, batch, lr_init, lr_min, beta1, beta2, eps, gradClip, patience, tag)
% β 线性 warm-up 的阶段（B）
    model = model0; best = model; best_rmse = inf; bad = 0;
    mom   = adam_init_moments(model);
    N = size(Xtr,1); idx_all=(1:N)'; t=0; warmEp = max(1, round(warmup_ratio*epochs));

    for ep = 1:epochs
        lr = cosine_lr(lr_init, lr_min, ep, epochs);
        if ep <= warmEp, beta = betaTarget * (ep/warmEp);
        else, beta = betaTarget; end

        idx = idx_all(randperm(N));
        for s=1:batch:N
            e=min(s+batch-1,N); idb=idx(s:e);
            [loss, g] = loss_and_grad_perleg(model, Xtr(idb,:), Ytr_n(idb,:), muY, sigY, ...
                                             FFDD(idb,:), L(idb,:), muL, sigL, ...
                                             alpha, beta, lambdaW, lambdaSmooth, huber_delta);
            g = grad_clip_all(g, gradClip);
            t=t+1; [model, mom] = adam_step(model, g, mom, t, lr, beta1, beta2, eps);
        end
        rmse_val = val_rmse_un(model, Xval, Un_val_real, muY, sigY);
        if rmse_val < best_rmse - 1e-9, best_rmse=rmse_val; best=model; bad=0;
        else, bad=bad+1; end

        if mod(ep,20)==0 || ep==1
            fprintf('[%s] ep %d/%d | beta=%.3f | val RMSE=%.6f | lr=%.2e\n', tag, ep, epochs, beta, rmse_val, lr);
        end
        if bad >= patience
            fprintf('[%s] early stop @ epoch=%d | best val RMSE=%.6f\n', tag, ep, best_rmse);
            break;
        end
    end
    model = best;
end

%% ---------- 工具：Huber/GELU/Cosine/Adam/GradClip/ValRMSE ----------
function y = gelu(x)
% Gaussian Error Linear Unit（近似实现）
    y = 0.5 * x .* (1 + tanh( sqrt(2/pi) * (x + 0.044715*(x.^3)) ));
end
function dy = dgelu(x)
% GELU 的导数（对上面近似的求导）
    t = sqrt(2/pi) * (x + 0.044715*(x.^3));
    th = tanh(t);
    sech2 = 1 - th.^2;
    dt_dx = sqrt(2/pi) * (1 + 3*0.044715*(x.^2));
    dy = 0.5*(1 + th) + 0.5*x.*sech2.*dt_dx;
end

function [L, dX] = huber_loss_and_grad(X, delta)
% 对矩阵 X 逐元素 Huber：|x|<=δ => 0.5x^2, 否则 δ(|x|-0.5δ)
    A = abs(X); 
    quad = (A <= delta);       % 二次区
    L = zeros(size(X));
    L(quad) = 0.5 * (X(quad).^2);
    L(~quad) = delta*(A(~quad) - 0.5*delta);
    dX = X; dX(~quad) = delta .* sign(X(~quad));
end

function lr = cosine_lr(lr_init, lr_min, ep, ep_max)
% 余弦退火（half cosine）
    cosv = 0.5*(1 + cos(pi * (ep-1)/(ep_max)));
    lr = lr_min + (lr_init - lr_min) * cosv;
end

function mom = adam_init_moments(m)
    Z=@(A) zeros(size(A));
    mom.mW1=Z(m.W1); mom.vW1=Z(m.W1);
    mom.mb1=Z(m.b1); mom.vb1=Z(m.b1);
    mom.mW2=Z(m.W2); mom.vW2=Z(m.W2);
    mom.mb2=Z(m.b2); mom.vb2=Z(m.b2);
    mom.mWl=Z(m.Wlin); mom.vWl=Z(m.Wlin);
    mom.mbl=Z(m.blin); mom.vbl=Z(m.blin);
    mom.mWs=Z(m.Wskip); mom.vWs=Z(m.Wskip);
    mom.mbs=Z(m.bskip); mom.vbs=Z(m.bskip);
end

function [model, mom] = adam_step(model, g, mom, t, lr, b1, b2, eps)
    upd = @(w,m,v) w - lr*(m./(1-b1^t))./(sqrt(v./(1-b2^t))+eps);
    % 一、二阶矩
    [mom.mW1, mom.vW1] = mstep(mom.mW1, mom.vW1, g.W1, b1, b2);
    [mom.mb1, mom.vb1] = mstep(mom.mb1, mom.vb1, g.b1, b1, b2);
    [mom.mW2, mom.vW2] = mstep(mom.mW2, mom.vW2, g.W2, b1, b2);
    [mom.mb2, mom.vb2] = mstep(mom.mb2, mom.vb2, g.b2, b1, b2);
    [mom.mWl, mom.vWl] = mstep(mom.mWl, mom.vWl, g.Wlin, b1, b2);
    [mom.mbl, mom.vbl] = mstep(mom.mbl, mom.vbl, g.blin, b1, b2);
    [mom.mWs, mom.vWs] = mstep(mom.mWs, mom.vWs, g.Wskip, b1, b2);
    [mom.mbs, mom.vbs] = mstep(mom.mbs, mom.vbs, g.bskip, b1, b2);
    % 更新
    model.W1    = upd(model.W1,    mom.mW1, mom.vW1);
    model.b1    = upd(model.b1,    mom.mb1, mom.vb1);
    model.W2    = upd(model.W2,    mom.mW2, mom.vW2);
    model.b2    = upd(model.b2,    mom.mb2, mom.vb2);
    model.Wlin  = upd(model.Wlin,  mom.mWl, mom.vWl);
    model.blin  = upd(model.blin,  mom.mbl, mom.vbl);
    model.Wskip = upd(model.Wskip, mom.mWs, mom.vWs);
    model.bskip = upd(model.bskip, mom.mbs, mom.vbs);
end

function [m,v] = mstep(m, v, g, b1, b2)
    m = b1*m + (1-b1)*g;
    v = b2*v + (1-b2)*(g.^2);
end

function g = grad_clip_all(g, clip)
    parts = [g.W1(:); g.b1(:); g.W2(:); g.b2(:); g.Wlin(:); g.blin(:); g.Wskip(:); g.bskip(:)];
    nrm = norm(parts);
    if nrm > clip
        scale = clip / max(nrm, eps);
        g.W1 = g.W1*scale; g.b1 = g.b1*scale;
        g.W2 = g.W2*scale; g.b2 = g.b2*scale;
        g.Wlin = g.Wlin*scale; g.blin = g.blin*scale;
        g.Wskip = g.Wskip*scale; g.bskip = g.bskip*scale;
    end
end

function g = zeros_like_model(m)
    Z = @(A) zeros(size(A));
    g.W1=Z(m.W1); g.b1=Z(m.b1);
    g.W2=Z(m.W2); g.b2=Z(m.b2);
    g.Wlin=Z(m.Wlin); g.blin=Z(m.blin);
    g.Wskip=Z(m.Wskip); g.bskip=Z(m.bskip);
end

function rmse = val_rmse_un(model, Xval, Un_val_real, muY, sigY)
    [Yn_val, ~] = forward_perleg(model, Xval, model.num_nodes);
    Un_hat = Yn_val .* sigY + muY;
    rmse = sqrt(mean((Un_hat - Un_val_real).^2, 'all'));
end

function Phi = poly_expand_nd(X, deg)
    [~, d] = size(X);
    Phi = X; % 一阶
    if deg >= 2
        for i=1:d
            for j=i:d
                Phi = [Phi, X(:,i).*X(:,j)];
            end
        end
    end
    if deg >= 3
        for i=1:d
            for j=i:d
                for k=j:d
                    Phi = [Phi, X(:,i).*X(:,j).*X(:,k)];
                end
            end
        end
    end
end
