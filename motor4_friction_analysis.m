%% 电机4摩擦力长期稳定性分析
% 功能：
% 1) 自动读取 PMAC 导出的 txt 数据
% 2) 解码 Global.motor4_torque
% 3) 换算为电机4驱动力（匀速段近似等于摩擦力）
% 4) 自动剔除换向段，只分析匀速段
% 5) 评估摩擦力是否随时间发生漂移（温度/磨损影响）

clear; clc; close all;

%% ======================== 用户参数设置 ========================
Kt = 0.73;              % 电机转矩常数，按你的实际参数填写
                        % 这里沿用你的公式：tau_Nm = torque_real * Kt / 1000
lead_mm = 10;           % 丝杠导程，mm
ratio = 1;              % 传动比，若电机与丝杠之间有减速器，请修改
eta = 1;                % 传动效率，若需考虑效率，请修改，如 0.9

cutoff_Hz = 2;          % 低通滤波截止频率(Hz)，建议 1~5 Hz
exclude_reverse_s = 1;  % 每次换向前后剔除时间(s)
min_seg_time_s = 2;     % 最短匀速段时长，小于该值的段丢弃

%% ======================== 选择 txt 文件 ========================
[file, path] = uigetfile('*.txt', '请选择 PMAC 导出的 txt 文件');
if isequal(file, 0)
    disp('未选择文件，程序结束。');
    return;
end
filename = fullfile(path, file);

%% ======================== 读取 txt 数据 ========================
opts = detectImportOptions(filename, ...
    'Delimiter', {' ', '\t', ','}, ...
    'ConsecutiveDelimitersRule', 'join');
opts.VariableNamingRule = 'preserve';

T = readtable(filename, opts);
varNames = string(T.Properties.VariableNames);

% 自动寻找列名
idx_time = find(contains(varNames, "时间") | contains(lower(varNames), "time"), 1);
idx_vel4 = find(contains(varNames, "Motor[4].ActVel"), 1);
idx_torque4 = find(contains(varNames, "Global.motor4_torque"), 1);

% 若没有 Global.motor4_torque，则尝试 Ptr.zzact_torque1
if isempty(idx_torque4)
    idx_torque4 = find(contains(varNames, "Ptr.zzact_torque1"), 1);
end

if isempty(idx_time)
    error('未找到时间列，请检查 txt 表头。');
end
if isempty(idx_vel4)
    error('未找到 Motor[4].ActVel 列，请检查 txt 表头。');
end
if isempty(idx_torque4)
    error('未找到电机4力矩列（Global.motor4_torque 或 Ptr.zzact_torque1）。');
end

% 取数据
t = double(T{:, idx_time});
v4 = double(T{:, idx_vel4});
torque_raw = double(T{:, idx_torque4});

% 去掉无效数据
valid = isfinite(t) & isfinite(v4) & isfinite(torque_raw);
t = t(valid);
v4 = v4(valid);
torque_raw = torque_raw(valid);

% 若时间不是严格递增，进行简单处理
[~, uniqueIdx] = unique(t, 'stable');
t = t(uniqueIdx);
v4 = v4(uniqueIdx);
torque_raw = torque_raw(uniqueIdx);

dt = median(diff(t));
fs = 1 / dt;

fprintf('采样频率估计 fs = %.3f Hz\n', fs);

%% ======================== 力矩解码 ========================
% 按你的方式：16位无符号 -> 有符号
torque_real = torque_raw;
torque_real(torque_raw > 32767) = torque_real(torque_raw > 32767) - 65536;

% 转换为电机输出力矩（N·m）
tau_motor = torque_real * Kt / 1000;

%% ======================== 滤波处理 ========================
% 对力矩低通滤波
Wn = cutoff_Hz / (fs / 2);
Wn = min(Wn, 0.99);
if Wn <= 0
    error('滤波截止频率设置不合理，请检查 cutoff_Hz 和采样频率。');
end

[b, a] = butter(4, Wn, 'low');
tau_motor_filt = filtfilt(b, a, tau_motor);

%% ======================== 力矩 -> 直线驱动力 ========================
% F = tau * ratio * eta * 2*pi / lead
force_linear = tau_motor_filt * ratio * eta * (2 * pi) / (lead_mm / 1000);   % N

% 若你还想看“滤波后的等效输出力矩”
tau_op = force_linear * (lead_mm / 1000) / (2 * pi) / (ratio * eta);        % N·m

%% ======================== 自动提取匀速段 ========================
% 思路：
% 1) 先找主速度幅值
% 2) 剔除换向附近
% 3) 保留连续匀速段

v_abs = abs(v4);
v_nonzero = v_abs(v_abs > 0);

if isempty(v_nonzero)
    error('速度列全为0，无法分析匀速段。');
end

v_ref = median(v_nonzero);     % 主匀速速度参考值
mask_speed = v_abs > 0.8 * v_ref;   % 速度足够接近匀速

% 找速度方向变化点（换向点）
sgn = sign(v4);
nz = find(sgn ~= 0);
changeIdx = [];

if ~isempty(nz)
    sgn_nz = sgn(nz);
    loc = find(diff(sgn_nz) ~= 0) + 1;
    changeIdx = nz(loc);
end

mask_const = mask_speed;
n_ex = round(exclude_reverse_s * fs);

for k = 1:numel(changeIdx)
    i1 = max(1, changeIdx(k) - n_ex);
    i2 = min(length(mask_const), changeIdx(k) + n_ex);
    mask_const(i1:i2) = false;
end

% 头尾也略去一点
mask_const(1:min(n_ex, end)) = false;
mask_const(max(1, end-n_ex+1):end) = false;

%% ======================== 分段统计 ========================
segTable = extractConstSegments(t, v4, force_linear, tau_motor_filt, mask_const, min_seg_time_s);

if isempty(segTable)
    error('没有提取到有效匀速段。请适当减小 exclude_reverse_s 或 min_seg_time_s。');
end

% 摩擦力大小：取绝对值
segTable.FrictionAbs_N = abs(segTable.ForceMean_N);

%% ======================== 总体统计 ========================
meanF = mean(segTable.FrictionAbs_N);
stdF  = std(segTable.FrictionAbs_N);
cvF   = stdF / meanF * 100;

% 分方向统计
forwardIdx = segTable.Direction > 0;
reverseIdx = segTable.Direction < 0;

meanF_fwd = mean(segTable.FrictionAbs_N(forwardIdx), 'omitnan');
meanF_rev = mean(segTable.FrictionAbs_N(reverseIdx), 'omitnan');

% 前10%和后10%对比，用于看长期漂移
nSeg = height(segTable);
k = max(1, round(0.1 * nSeg));

F_start = mean(segTable.FrictionAbs_N(1:k), 'omitnan');
F_end   = mean(segTable.FrictionAbs_N(end-k+1:end), 'omitnan');
drift_pct = (F_end - F_start) / F_start * 100;

% 线性趋势
p = polyfit(segTable.TimeMean_s, segTable.FrictionAbs_N, 1);
trend_slope_N_per_s = p(1);
trend_total_N = polyval(p, segTable.TimeMean_s(end)) - polyval(p, segTable.TimeMean_s(1));

%% ======================== 结果输出 ========================
fprintf('\n==================== 电机4匀速段摩擦力统计 ====================\n');
fprintf('匀速段个数                 = %d\n', height(segTable));
fprintf('摩擦力平均值 |F|           = %.4f N\n', meanF);
fprintf('摩擦力标准差               = %.4f N\n', stdF);
fprintf('变异系数 CV                = %.2f %%\n', cvF);
fprintf('正向匀速平均摩擦力         = %.4f N\n', meanF_fwd);
fprintf('反向匀速平均摩擦力         = %.4f N\n', meanF_rev);
fprintf('前10%%段平均摩擦力          = %.4f N\n', F_start);
fprintf('后10%%段平均摩擦力          = %.4f N\n', F_end);
fprintf('首尾相对变化               = %.2f %%\n', drift_pct);
fprintf('线性趋势斜率               = %.6f N/s\n', trend_slope_N_per_s);
fprintf('全时段拟合总漂移量         = %.4f N\n', trend_total_N);

if abs(drift_pct) < 5
    fprintf('结论判断：摩擦力整体较稳定，温度/磨损影响不明显。\n');
elseif abs(drift_pct) < 10
    fprintf('结论判断：摩擦力存在一定漂移，可能有轻微温升或磨损影响。\n');
else
    fprintf('结论判断：摩擦力漂移较明显，建议重点检查温升、润滑和磨损。\n');
end

%% ======================== 保存结果 ========================
[~, nameOnly, ~] = fileparts(file);
outFile = fullfile(path, [nameOnly, '_motor4_friction_segments.csv']);
writetable(segTable, outFile);
fprintf('分段结果已保存到：\n%s\n', outFile);

%% ======================== 绘图 ========================
figure('Color','w','Position',[100 80 1400 900]);

% 1. 原始/滤波后力矩
subplot(3,1,1);
plot(t, tau_motor, '-', 'LineWidth', 0.8); hold on;
plot(t, tau_motor_filt, '-', 'LineWidth', 1.5);
grid on;
xlabel('Time (s)');
ylabel('Torque (N·m)');
title('Motor 4 Torque');
legend('Raw decoded torque','Filtered torque');

% 2. 实时驱动力（匀速段高亮）
subplot(3,1,2);
plot(t, force_linear, '-', 'LineWidth', 1); hold on;
plot(t(mask_const), force_linear(mask_const), '.', 'MarkerSize', 6);
grid on;
xlabel('Time (s)');
ylabel('Force (N)');
title('Motor 4 Linear Driving Force (Constant-speed segments highlighted)');
legend('Filtered force','Constant-speed samples');

% 3. 每个匀速段的平均摩擦力
subplot(3,1,3);
hold on;
plot(segTable.TimeMean_s(forwardIdx), segTable.FrictionAbs_N(forwardIdx), 'o', 'LineWidth', 1.2);
plot(segTable.TimeMean_s(reverseIdx), segTable.FrictionAbs_N(reverseIdx), 's', 'LineWidth', 1.2);

tt = linspace(segTable.TimeMean_s(1), segTable.TimeMean_s(end), 200);
plot(tt, polyval(p, tt), '--', 'LineWidth', 1.8);

grid on;
xlabel('Time (s)');
ylabel('|Friction force| (N)');
title('Mean Friction Force of Each Constant-speed Segment');
legend('Forward','Reverse','Linear trend','Location','best');

sgtitle('Long-term Stability Analysis of Motor 4 Friction Force');

%% ======================== 局部函数 ========================
function segTable = extractConstSegments(t, v, F, tau, mask_const, min_seg_time_s)

idx = find(mask_const);
if isempty(idx)
    segTable = table();
    return;
end

cutPos = [1; find(diff(idx) > 1) + 1; numel(idx) + 1];

segID = [];
tStart = [];
tEnd = [];
tMean = [];
dirSeg = [];
durSeg = [];
vMean = [];
forceMean = [];
forceStd = [];
tauMean = [];
tauStd = [];

cnt = 0;

for i = 1:length(cutPos)-1
    id = idx(cutPos(i):cutPos(i+1)-1);

    if numel(id) < 3
        continue;
    end

    duration = t(id(end)) - t(id(1));
    if duration < min_seg_time_s
        continue;
    end

    dir_now = sign(mean(v(id)));
    if dir_now == 0
        continue;
    end

    cnt = cnt + 1;
    segID(end+1,1) = cnt;
    tStart(end+1,1) = t(id(1));
    tEnd(end+1,1) = t(id(end));
    tMean(end+1,1) = mean(t(id));
    dirSeg(end+1,1) = dir_now;
    durSeg(end+1,1) = duration;
    vMean(end+1,1) = mean(v(id));
    forceMean(end+1,1) = mean(F(id));
    forceStd(end+1,1) = std(F(id));
    tauMean(end+1,1) = mean(tau(id));
    tauStd(end+1,1) = std(tau(id));
end

segTable = table(segID, tStart, tEnd, tMean, dirSeg, durSeg, ...
    vMean, forceMean, forceStd, tauMean, tauStd, ...
    'VariableNames', {'SegmentID','TimeStart_s','TimeEnd_s','TimeMean_s', ...
    'Direction','Duration_s','VelocityMean','ForceMean_N','ForceStd_N', ...
    'TorqueMean_Nm','TorqueStd_Nm'});

end