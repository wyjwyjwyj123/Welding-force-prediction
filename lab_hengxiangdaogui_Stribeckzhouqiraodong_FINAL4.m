clear; clc; close all;
%%------------Stribeck摩擦 + 周期扰动（分组拟合 + 参数聚类；动态fc）----------------------

%%------------------参数配置----------------------
Kt = 23.9;               % 额定扭矩 [N·m]（手册千分比换算：tau=Y*(Kt/1000)）
lead = 10;               % 丝杠导程 [mm/rev]
cts_per_mm = 8388608 / lead;
T_servo = 0.001;         % Servo周期 [s]
fs = 100;                % 采样频率 [Hz]
n_remove = 50;           % 删除开头结尾数据个数

% 速度档 → 截止频率映射（Hz）
speed_list = [0.5, 1, 2, 3, 4, 8, 12, 16, 20];
fc_list    = [0.1, 0.2, 0.3, 0.6, 0.8, 1.2, 1.8, 2.0, 4.2];

% 负载档（不参与摩擦模型，但用于分组显示）
load_list = [4.00, 16.65, 29.55];

% 扰动频率/拟合设置（位置域）
K_fft        = 5;        % 每组选取的主频个数
lambda_ridge = 1e-3;     % 岭正则强度
smooth_win   = 11;       % 位置域残差平滑窗口（点数，奇数）

% 聚类个数
K_cluster    = 2;

% 已辨识的 Stribeck 参数（你给定）
p_stribeck = [1476.19646952956, 2062.90198154615, 2.67820409291784, 1.51849592528505, 12.3487957466958];
friction_model = @(p, v) sign(v) .* (p(1) + (p(2)-p(1)) .* exp(-abs(v./p(3)).^p(4))) + p(5).*v;

%%------------------容器----------------------
Group = struct('i',{},'j',{},'q',{},'v',{},'F',{}, ...
               'F_filt',{},'F_fric',{},'res_q',{}, ...
               'freqs',{},'p_dist',{}, ...
               'rmse_stribeck',{},'rmse_group',{},'rmse_cluster',{});
results = [];   % 保存 (目标速度, 负载, v_avg, f_avg)
g = 0;

%%------------------逐组读数/滤波/残差/扰动拟合----------------------
for i = 0:8
    for j = 1:3
        filename = sprintf('1-%d-%d.txt', i, j);
        if ~isfile(filename), continue; end

        % --- 读数据 ---
        T = readtable(filename, 'Delimiter', ' ');
        time_s = T{:,1};
        position_mm = T{:,2};
        velocity = T{:,3};
        torque_raw = T{:,10};

        % --- 去头尾 ---
        valid_idx = (n_remove+1):(length(torque_raw)-n_remove);
        if numel(valid_idx) < 200, continue; end
        position_mm = position_mm(valid_idx);
        velocity    = velocity(valid_idx);
        torque_raw  = torque_raw(valid_idx);

        % --- 补码解码（千分比）→ 扭矩 → 轴向力 ---
        Y = double(torque_raw);
        Y(Y > 32767) = Y(Y > 32767) - 65536;            % 千分比
        tau_Nm = Y * (Kt/1000);                         % N·m
        force_linear = tau_Nm * (2*pi/(lead/1000));     % N

        % --- 速度（mm/s） ---
        velocity_linear = (velocity / cts_per_mm) / T_servo;

        % --- 按速度档动态选择fc并滤波 ---
        fc = fc_list(i+1);
        [b, a] = butter(4, fc/(fs/2));
        force_filtered = filtfilt(b, a, force_linear);

        % --- 记录均值（用于 sanity check/表格） ---
        v_avg = mean(velocity_linear);
        f_avg = mean(force_filtered);
        results = [results; speed_list(i+1), load_list(j), v_avg, f_avg];

        % --- 基于Stribeck预测，得到残差（时间序列） ---
        F_fric = friction_model(p_stribeck, velocity_linear);
        resid_t = force_filtered - F_fric;

        % --- 位置域：对 (q,resid) 去重 & 均匀重采样 & 平滑 ---
        [q_u, iu] = unique(position_mm, 'stable');
        r_u = resid_t(iu);
        q_uniform = linspace(min(q_u), max(q_u), 1200).';
        r_uniform = interp1(q_u, r_u, q_uniform, 'pchip');
        r_uniform = smoothdata(r_uniform, 'gaussian', smooth_win);  % 弱平滑以抑制高频毛刺

        % --- 位置域 FFT 寻找主频 ---
        L   = numel(q_uniform);
        dq  = mean(diff(q_uniform));
        fsq = 1/dq;                         % samples per mm
        r_d = detrend(r_uniform,'linear') .* hann(L);   % 去趋势+加窗
        Yf  = fft(r_d);
        P2  = abs(Yf/L);
        P1  = P2(1:floor(L/2)+1); P1(2:end-1) = 2*P1(2:end-1);
        fq  = (0:floor(L/2))' * (fsq/L);    % cycles/mm

        % 忽略过低频率（避免把趋势项当正弦）
        low_cut = 1/((q_uniform(end)-q_uniform(1))*0.8);
        valid_f = find(fq > low_cut);
        if isempty(valid_f), continue; end
        K_use = min(K_fft, numel(valid_f)-1);
        [~, locs] = maxk(P1(valid_f), K_use);
        f_grp = sort(fq(valid_f(locs)));    % 本组主频（位置域）

        % --- 岭回归拟合扰动：r ≈ c0 + c1*q + Σ[a_k sin(2π f_k q) + b_k cos(2π f_k q)] ---
        q = q_uniform; r = r_uniform; L = numel(q);
        if K_use > 0
            S = sin(2*pi * q * f_grp(:)');  % L×K
            C = cos(2*pi * q * f_grp(:)');  % L×K
            Phi = [ones(L,1), q, S, C];     % L×(2+2K)
            penal = [0, 1, ones(1, 2*K_use)];  % 不惩罚常数项
        else
            Phi = [ones(L,1), q];
            penal = [0, 1];
        end
        % 岭回归解
        R = diag(penal);
        p_ls = (Phi.'*Phi + lambda_ridge*R) \ (Phi.'*r);

        % 固定参数长度(2+2*K_fft)，不足补零，便于后续聚类
        p_group = zeros(1, 2 + 2*K_fft);
        p_group(1:2) = p_ls(1:2);
        if K_use > 0
            p_group(3:2+K_use) = p_ls(3:2+K_use);                         % a_k
            p_group(3+K_fft : 3+K_fft+K_use-1) = p_ls(3+K_use : 2+2*K_use); % b_k
        end

        % --- 存入本组 ---
        g = g + 1;
        Group(g).i = i; Group(g).j = j;
        Group(g).q = position_mm;
        Group(g).v = velocity_linear;
        Group(g).F = force_linear;
        Group(g).F_filt = force_filtered;
        Group(g).F_fric = F_fric;
        Group(g).res_q  = r_uniform;
        Group(g).freqs  = f_grp;
        Group(g).p_dist = p_group;
    end
end

if g==0
    error('未找到有效数据。');
end
fprintf('共处理 %d 组数据。\n', g);

%%------------------对所有扰动参数做聚类----------------------
p_mat = vertcat(Group.p_dist);   % [G × (2+2*K_fft)]
opts_k = statset('MaxIter', 1000);
[idxC, Cparams] = kmeans(p_mat, K_cluster, 'Replicates', 20, 'Options', opts_k);

% 将聚类编号回写
for t = 1:g
    Group(t).cluster = idxC(t);
end

%%------------------基于“本组系数/聚类中心”重建与评估----------------------
for t = 1:g
    % 取本组频率（长度可能<K_fft）
    f_grp = Group(t).freqs(:).';
    K_use = numel(f_grp);
    q = Group(t).q;
    v = Group(t).v;
    F_fric = friction_model(p_stribeck, v);

    % 本组系数
    pg = Group(t).p_dist;
    a_g = pg(3 : 2+K_use);
    b_g = pg(3+K_fft : 3+K_fft+K_use-1);

    if K_use > 0
        Sg = sin(2*pi * q * f_grp); Cg = cos(2*pi * q * f_grp);
        F_dist_g = pg(1) + pg(2)*q + Sg*a_g.' + Cg*b_g.';
    else
        F_dist_g = pg(1) + pg(2)*q;
    end
    F_total_g = F_fric + F_dist_g;

    % 聚类中心系数（同一长度取前K_use个 a/b）
    pc = Cparams( Group(t).cluster, : );
    a_c = pc(3 : 2+K_use);
    b_c = pc(3+K_fft : 3+K_fft+K_use-1);
    if K_use > 0
        F_dist_c = pc(1) + pc(2)*q + Sg*a_c.' + Cg*b_c.';
    else
        F_dist_c = pc(1) + pc(2)*q;
    end
    F_total_c = F_fric + F_dist_c;

    % 评估（对滤波后的力）
    fu = Group(t).F_filt;
    Group(t).rmse_stribeck = sqrt(mean((F_fric - fu).^2));
    Group(t).rmse_group   = sqrt(mean((F_total_g - fu).^2));
    Group(t).rmse_cluster = sqrt(mean((F_total_c - fu).^2));
end

%%------------------可视化：逐组显示----------------------
figure_id = 1;
for t = 1:g
    q = Group(t).q;
    fu = Group(t).F_filt;
    v  = Group(t).v;
    F_fric = Group(t).F_fric;
    f_grp  = Group(t).freqs(:).';
    K_use  = numel(f_grp);

    pg = Group(t).p_dist;
    pc = Cparams( Group(t).cluster, : );

    if K_use>0
        Sg = sin(2*pi * q * f_grp); Cg = cos(2*pi * q * f_grp);
        a_g = pg(3:2+K_use);   b_g = pg(3+K_fft:3+K_fft+K_use-1);
        a_c = pc(3:2+K_use);   b_c = pc(3+K_fft:3+K_fft+K_use-1);
        F_dist_g = pg(1)+pg(2)*q + Sg*a_g.' + Cg*b_g.';
        F_dist_c = pc(1)+pc(2)*q + Sg*a_c.' + Cg*b_c.';
    else
        F_dist_g = pg(1)+pg(2)*q;
        F_dist_c = pc(1)+pc(2)*q;
    end
    F_total_g = F_fric + F_dist_g;
    F_total_c = F_fric + F_dist_c;

    figure(figure_id); clf;
    plot(q, fu, 'k.', 'DisplayName','实际力(滤波)'); hold on;
        plot(q, F_fric, 'b-', 'LineWidth',1.0, ...
        'DisplayName', sprintf('仅Stribeck摩擦 RMSE=%.2f', Group(t).rmse_stribeck));
    plot(q, F_total_g, 'r-', 'LineWidth',1.6, 'DisplayName',sprintf('摩擦+扰动(本组) RMSE=%.2f', Group(t).rmse_group));
    plot(q, F_total_c, 'Color',[1 0.5 0], 'LineWidth',1.4, 'DisplayName',sprintf('摩擦+扰动(聚类) RMSE=%.2f', Group(t).rmse_cluster));
    grid on; xlabel('位置 q (mm)'); ylabel('推力 F (N)');
    title(sprintf('组(%d,%d) | 速度档=%.1f mm/s | 类 %d', Group(t).i, Group(t).j, speed_list(Group(t).i+1), Group(t).cluster));
    legend('Location','best');
    figure_id = figure_id + 1;
end

%%------------------结果表（可选）----------------------
results_table = array2table(results, ...
    'VariableNames', {'目标速度_mm_s','末端负载_kg','平均速度_mm_s','平均推力_N'});
disp(results_table(1:min(9,height(results_table)),:)); % 摘要显示

