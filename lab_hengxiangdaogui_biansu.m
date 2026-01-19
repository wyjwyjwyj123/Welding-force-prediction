clear; clc; close all;

%% ---------- 参数配置 ----------
Kt = 23.9;                % 电机力矩常数 N·m
lead = 10;                % 丝杠导程 mm/rev
cts_per_mm = 8388608 / lead;
T_servo = 0.001; fs = 100; n_remove = 40;
load_list = [4.00, 16.65, 29.55];

% 摩擦力模型
friction_model = @(p, v) sign(v) .* (p(1) + (p(2) - p(1)) .* exp(-abs(v ./ p(3)).^p(4))) + p(5) .* v;

p_fri = [1476.19646952956	2062.90198154615	2.67820409291784	1.51849592528505	12.3487957466958];
P_cluster = [10.5054181956378	0.121437218034471	-57237430.6894932	-683964586.155523	4.71020844029184	-1.90609070217209	7.72054588825043	1142527691.18767	192288017.026151	-458587924.957076];
frequencies = [5.01247701414358e-06
0.000100249540282872
1.00249540282872e-05
8.01996322262972e-05
3.00748620848615e-05];
disturbance_model_cluster = @(q) ...
    P_cluster(1)*sin(2*pi*frequencies(1)*q) + P_cluster(2)*cos(2*pi*frequencies(1)*q) + ...
    P_cluster(3)*sin(2*pi*frequencies(2)*q) + P_cluster(4)*cos(2*pi*frequencies(2)*q) + ...
    P_cluster(5)*sin(2*pi*frequencies(3)*q) + P_cluster(6)*cos(2*pi*frequencies(3)*q) + ...
    P_cluster(7)*sin(2*pi*frequencies(4)*q) + P_cluster(8)*cos(2*pi*frequencies(4)*q) + ...
    P_cluster(9)*sin(2*pi*frequencies(5)*q) + P_cluster(10)*cos(2*pi*frequencies(5)*q);

% ----- 输出初始化 -----
rmse_list = [];


%% ---------- 循环处理三组数据 ----------
for j = 1:3
    filename = sprintf('2-1-%d.txt', j);
    if ~isfile(filename), warning('缺少文件 %s，跳过...', filename); continue; end

    % === 数据读取 ===
    data = readtable(filename, 'Delimiter', ' ', 'MultipleDelimsAsOne', true);
    q = data{:,2};
    velocity = data{:,3};
    torque_raw = data{:,10};

    % === 解码电流 ===
    torque_real = torque_raw;
    torque_real(torque_raw > 32767) = torque_raw(torque_raw > 32767) - 65536;
    tau_Nm = torque_real * Kt / 1000;                        % 力矩（Nm）

    % === 单位转换 ===
    velocity_linear = (velocity / cts_per_mm) / T_servo;    % mm/s
    dq = velocity_linear;
    ddq = gradient(dq, T_servo);

    % === 数据裁剪 ===
    valid_idx = (n_remove+1):(length(q)-n_remove);
    q = q(valid_idx); dq = dq(valid_idx); ddq = ddq(valid_idx); tau_Nm = tau_Nm(valid_idx);
    Data_fri=[dq];

    % === 滤波处理 ===
    force_linear = tau_Nm * (2 * pi / (lead / 1000));
    v_avg = mean(dq);
    fc = 0.5 * abs(v_avg);
    [b, a] = butter(4, fc / (fs / 2));
    force_filtered = filtfilt(b, a, force_linear);
    tau_op = force_filtered * (lead / 1000) / (2 * pi);  % 滤波后的力矩


    % === 动力学+载荷===

%%=======================================step1：计算变速tao4动力学=======================================
%%-----------------本程序是给定末端轨迹，计算2T2R搅拌摩擦焊接系统的关节驱动力/力矩-------------------
    %生成轨迹
    [mt,nt]=size(q'/1000);
    ZZZ=zeros(nt,1);
    AAA=zeros(nt,1);
    BBB=zeros(nt,1);
    NC_1=[ZZZ,q/1000,AAA,BBB];
  
    [mt,nt]=size(NC_1');

    delta_t=0.1;%%%插补时间(s)
    total_t=delta_t*nt;%%%总时间(s)
    
    t_v=0:delta_t:total_t-delta_t;%%%差分计算速度
    t_a=0:delta_t:total_t-2*delta_t;%%%差分计算加速度
    t=0:delta_t:total_t-3*delta_t;%%%运行
    
    [mt0,nt0]=size(t);
     %%参数设定
    a=165/1000; %动平台球副A间的距离
    b=240/1000; %静平台B间的距离，B为Z3移动关节限位时转动副O所在的位置。机器人基座标系在B1-B3张成的平面内
    l=350/1000; %连杆的长度
    e1=115/1000; %球副A平面的中心到动平台前端面距离
    
    l3=58/1000; %电主轴端面到动平台前端面的距离
    ld=45.16/1000;%153/1000; %搅拌针尖点到电主轴端面距离（刀补）
    ee=e1+l3+ld; %搅拌针尖点P到球副A平面的中心的距离
    d0=629.87/1000+ee; %341.87/1000从R副到球副面的距离
    
    %%%惯性参数
    p=12/1000;%%%丝杠导程
    
    q_C1i=[-7.14,-71.35,-120.04]'/1000;%%%%移动副的质心到A1，i的距离在末端瞬时坐标系下的度量
    m1i=32.775;
    I_C1i=[384885273.30,78526415.93,86323706.39;78526415.93,358579839.72,-56122104.33;86323706.39,-56122104.33,348666141.86]/10^9;%%%%%%相对于质心的惯性张量;
    
    q_C2i=[14.92,107.38,-20.52]'/1000;%%%%
    m2i=23.589;
    I_C2i=[732186709.91,92284080.02,-203541417.46;92284080.02,669070691.72,-82333869.98;-203541417.46,-82333869.98,632486528.57]/10^9;%%%%%%相对于质心的惯性张量;
    
    md=39.707;%%%动平台
    r_PCd=[0.004,-0.005,-167.747]'/1000;%%%%动平台质心在A6坐标系下的度量。
    I_Cd=[553499.970,-4.928,-34.840;-4.928,553490.590,5.404;-34.840,5.404,848580.964]/10^9;
    
    m14=1480.314;
    Is=336960.783/10^9;%%%%%%%丝杠转动惯量343240.16/10^9
    
    g=[0,-9.80665,0,0,0,0]';
    
    %%末端给定负载
    TaoL=load_list(j)*g;
    
    %%方位角
    gamma1=-2*pi/3;
    gamma2=2*pi/3;
    gamma3=0;
    
    %%alpha：x0与bi之间的夹角
    alpha_1=5*pi/6;
    alpha_2=pi/6;
    alpha_3=-pi/2;
    
    b1=b*[cos(alpha_1);sin(alpha_1);0];
    b2=b*[cos(alpha_2);sin(alpha_2);0];
    b3=b*[cos(alpha_3);sin(alpha_3);0];
    
    %%相对于K0的姿态矩阵，初始都是和K0平行的
    R0=[eye(3,3)];
    
    R11=R0*Rotz(gamma1);
    R12=R0*Rotz(gamma2);
    R13=R0*Rotz(gamma3);
    
    s11=[0;0;1];
    s12=[0;0;1];
    s13=[0;0;1];
    s14=[1;0;0];
    
    s21=Rotz(gamma1)*[1;0;0];
    s22=Rotz(gamma2)*[1;0;0];
    s23=Rotz(gamma3)*[1;0;0];
    
    n11=cross(s11,s21)/norm(cross(s13,s23));
    n12=cross(s12,s22)/norm(cross(s12,s22));
    n13=cross(s13,s23)/norm(cross(s13,s23));             
    %%%%%%%%%%##########计算机器人末端的速度旋量和加速度旋量##########%%%%%%%%%%
    theta11=[];
    theta12=[];
    theta13=[];
    theta14=[];
    RPX=[];
    PSI=[];
    THETA=[];

    for ii=1:nt
        Z=NC_1(ii,1);%单位m
        X=NC_1(ii,2);
        A=NC_1(ii,3);%角度单位弧度
        B=NC_1(ii,4);
    
        %%AB转psitheta
        psi_0 = pi-atan2(cos(A)*sin(B),-sin(A));
        theta_0 = acos(cos(A)*cos(B));
        phi_0=-psi_0;
    
        %%%%%刀轴姿态
        R_0 = [ cos(psi_0)*cos(phi_0)-sin(psi_0)*cos(theta_0)*sin(phi_0),  -cos(psi_0)*sin(phi_0)-sin(psi_0)*cos(theta_0)*cos(phi_0),   sin(psi_0)*sin(theta_0);
              sin(psi_0)*cos(phi_0)+cos(psi_0)*cos(theta_0)*sin(phi_0),  -sin(psi_0)*sin(phi_0)+cos(psi_0)*cos(theta_0)*cos(phi_0),  -cos(psi_0)*sin(theta_0);
              sin(theta_0)*sin(phi_0),                              sin(theta_0)*cos(phi_0),                              cos(theta_0)          ];
        
        rpx_0=1/2*a*(1-cos(theta_0))*sin(2*psi_0)+ee*sin(psi_0)*sin(theta_0);
        rpy_0=1/2*a*(1-cos(theta_0))*cos(2*psi_0)-ee*cos(psi_0)*sin(theta_0);
    
        rp_0=[rpx_0;rpy_0;Z+d0];
    
        as1_0=(a/b)*b1;
        as2_0=(a/b)*b2;
        as3_0=(a/b)*b3;
        es_0=ee*[0;0;1];
        
        a1_0=R_0*as1_0;
        a2_0=R_0*as2_0;
        a3_0=R_0*as3_0;
        e_0=R_0*es_0;
        
        c1_0=a1_0-e_0;
        c2_0=a2_0-e_0;
        c3_0=a3_0-e_0;
               
        cs31_0=rp_0+c1_0-b1;
        cs32_0=rp_0+c2_0-b2;
        cs33_0=rp_0+c3_0-b3;
    
        s31_0=[1/l*cs31_0(1);1/l*cs31_0(2);sqrt(1-(1/l*cs31_0(1))^2-(1/l*cs31_0(2))^2)];
        s32_0=[1/l*cs32_0(1);1/l*cs32_0(2);sqrt(1-(1/l*cs32_0(1))^2-(1/l*cs32_0(2))^2)];
        s33_0=[1/l*cs33_0(1);1/l*cs33_0(2);sqrt(1-(1/l*cs33_0(1))^2-(1/l*cs33_0(2))^2)];
        
        q1_0=s11'*(rp_0-b1+c1_0-l*s31_0);
        q2_0=s12'*(rp_0-b2+c2_0-l*s32_0);
        q3_0=s13'*(rp_0-b3+c3_0-l*s33_0);
        q4_0=X-rpx_0;
    
        theta11(ii)=q1_0;
        theta12(ii)=q2_0;
        theta13(ii)=q3_0;
        theta14(ii)=q4_0;
        RPX(ii)=rpx_0;
        PSI(ii)=psi_0;
        THETA(ii)=theta_0;
    
        PXYZ(:,ii)=rp_0;
    end
        RPX=RPX(:);
        PXYZ = PXYZ(:, 1:end-2);
    
    %% 直接求导方法求驱动的速度/加速度
    mada_v1=gradient(theta11, t_v);
    mada_v2=gradient(theta12, t_v);
    mada_v3=gradient(theta13, t_v);
    % mada_v4=gradient(theta14, t_v);
    mada_v4=dq'/1000;
    mada_a1=gradient(mada_v1, t_v);
    mada_a2=gradient(mada_v2, t_v);
    mada_a3=gradient(mada_v3, t_v);
    mada_a4=ddq'/1000;
    
    %% SW导入驱动的速度/加速度
    % mada_v1= mada_v1(1:end-2,:)'/1000;
    % mada_v2= mada_v2(1:end-2,:)'/1000;
    % mada_v3= mada_v3(1:end-2,:)'/1000;
    % mada_v4= mada_v4(1:end-2,:)'/1000;
    % mada_a1= mada_a1(1:end-2,:)'/1000;
    % mada_a2= mada_a2(1:end-2,:)'/1000;
    % mada_a3= mada_a3(1:end-2,:)'/1000;
    % mada_a4= mada_a4(1:end-2,:)'/1000;
    
    %%并联机构导致的横向速度和加速度 
    Rpx_v=gradient(RPX, t_v);
    Rpx_a=gradient(Rpx_v, t_v);
    
    ke_xi_hat_ta14=[s14;zeros(3,1)];

    Tao=[];%%末端加力的情况下
    Q1=[];%
    Q2=[];%
    Q3=[];%
    Q4=[];%

    ke_xi_tp11=[];%%%末端速度
    ke_xi_ap11=[];%%%末端加速度
    for ii=1:nt0
        Z=NC_1(ii,1);%单位m
        X=NC_1(ii,2);
        A=NC_1(ii,3);%角度单位弧度
        B=NC_1(ii,4);
    
    
        %%AB转psitheta
        psi=pi-atan2(cos(A)*sin(B),-sin(A));
        theta=acos(cos(A)*cos(B));
        phi=-psi;
    
        %%%%%刀轴姿态
        R = [ cos(psi)*cos(phi)-sin(psi)*cos(theta)*sin(phi),  -cos(psi)*sin(phi)-sin(psi)*cos(theta)*cos(phi),   sin(psi)*sin(theta);
              sin(psi)*cos(phi)+cos(psi)*cos(theta)*sin(phi),  -sin(psi)*sin(phi)+cos(psi)*cos(theta)*cos(phi),  -cos(psi)*sin(theta);
              sin(theta)*sin(phi),                              sin(theta)*cos(phi),                              cos(theta)          ];
                
        rpx=1/2*a*(1-cos(theta))*sin(2*psi)+ee*sin(psi)*sin(theta);
        rpy=1/2*a*(1-cos(theta))*cos(2*psi)-ee*cos(psi)*sin(theta);
    
        rp=[rpx;rpy;Z+d0];
    
    
        %%计算横向导轨的速度和加速度
        as1=(a/b)*b1;
        as2=(a/b)*b2;
        as3=(a/b)*b3;
        es=ee*[0;0;1];
        
        a1=R*as1;
        a2=R*as2;
        a3=R*as3;
        e=R*es;
        
        c1=a1-e;
        c2=a2-e;
        c3=a3-e;
        
        cs31=rp+c1-b1;
        cs32=rp+c2-b2;
        cs33=rp+c3-b3;
    
        s31=[1/l*cs31(1);1/l*cs31(2);sqrt(1-(1/l*cs31(1))^2-(1/l*cs31(2))^2)];
        s32=[1/l*cs32(1);1/l*cs32(2);sqrt(1-(1/l*cs32(1))^2-(1/l*cs32(2))^2)];
        s33=[1/l*cs33(1);1/l*cs33(2);sqrt(1-(1/l*cs33(1))^2-(1/l*cs33(2))^2)];
        
        q1=s11'*(rp-b1+c1-l*s31);
        q2=s12'*(rp-b2+c2-l*s32);
        q3=s13'*(rp-b3+c3-l*s33);
        q4=X-rpx;
        
        theta21=acos(s11'*s31)*(Normalization(cross(s11,s31))'*s21);
        theta22=acos(s12'*s32)*(Normalization(cross(s12,s32))'*s22);
        theta23=acos(s13'*s33)*(Normalization(cross(s13,s33))'*s23);
        
        %%相对于K0的姿态矩阵，初始都是和K0平行的，R2i表示支链i中第二个坐标系相对K0的姿态矩阵，
        
        R21=R11*Rotz(pi/2)*Rotx(pi/2)*Rotz(theta21);
        R22=R12*Rotz(pi/2)*Rotx(pi/2)*Rotz(theta22);
        R23=R13*Rotz(pi/2)*Rotx(pi/2)*Rotz(theta23);
        
        R5_s1=Rotx(-pi/2)*Rotz(-pi/2)*Rotz(-gamma1);
        R5_s2=Rotx(-pi/2)*Rotz(-pi/2)*Rotz(-gamma2);
        R5_s3=Rotx(-pi/2)*Rotz(-pi/2)*Rotz(-gamma3);
        
        R2_51=R21'*R*R5_s1';
        R2_52=R22'*R*R5_s2';
        R2_53=R23'*R*R5_s3';
        
        theta31=atan2(R2_51(1,3),R2_51(3,3));
        theta41=asin(-R2_51(2,3));
        theta51=atan2(R2_51(2,1),R2_51(2,2));
        
        theta32=atan2(R2_52(1,3),R2_52(3,3));
        theta42=asin(-R2_52(2,3));
        theta52=atan2(R2_52(2,1),R2_52(2,2));
        
        theta33=atan2(R2_53(1,3),R2_53(3,3));
        theta43=asin(-R2_53(2,3));
        theta53=atan2(R2_53(2,1),R2_53(2,2));
        
        R31=R21*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(theta31);
        R32=R22*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(theta32);
        R33=R23*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(theta33);
        
        R41=R31*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(theta41);
        R42=R32*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(theta42);
        R43=R33*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(theta43);
        
        R51=R41*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(theta51);
        R52=R42*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(theta52);
        R53=R43*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(theta53);
        
        R61=R51*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(-gamma1);
        R62=R52*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(-gamma2);
        R63=R53*Rotx(-pi/2)*Rotz(-pi/2)*Rotz(-gamma3);
    
        s41=R41(:,3);
        s42=R42(:,3);
        s43=R43(:,3);
    
        s51=R51(:,3);
        s52=R52(:,3);
        s53=R53(:,3); 
        
        ke_xi_hat_ta11=[s11;zeros(3,1)];
        ke_xi_hat_ta12=[s12;zeros(3,1)];
        ke_xi_hat_ta13=[s13;zeros(3,1)];
    
        ke_xi_hat_ta21=[cross((c1-l*s31),s21);s21];
        ke_xi_hat_ta22=[cross((c2-l*s32),s22);s22];
        ke_xi_hat_ta23=[cross((c3-l*s33),s23);s23]; 
    
        ke_xi_hat_ta31=[cross(c1,s31);s31];
        ke_xi_hat_ta32=[cross(c2,s32);s32];
        ke_xi_hat_ta33=[cross(c3,s33);s33]; 
    
        ke_xi_hat_ta41=[cross(c1,s41);s41];
        ke_xi_hat_ta42=[cross(c2,s42);s42];
        ke_xi_hat_ta43=[cross(c3,s43);s43];
    
        ke_xi_hat_ta51=[cross(c1,s51);s51];
        ke_xi_hat_ta52=[cross(c2,s52);s52];
        ke_xi_hat_ta53=[cross(c3,s53);s53];
    
        ke_xi_hat_tc11=[cross((c1-l*s31),n11);n11];
        ke_xi_hat_tc12=[cross((c2-l*s32),n12);n12];
        ke_xi_hat_tc13=[cross((c3-l*s33),n13);n13];  
    
        ke_xi_hat_wc11=[s21;cross(c1,s21)];
        ke_xi_hat_wc12=[s22;cross(c2,s22)];
        ke_xi_hat_wc13=[s23;cross(c3,s23)];
    
        ke_xi_hat_wa11=[s31;cross(c1,s31)];
        ke_xi_hat_wa12=[s32;cross(c2,s32)];
        ke_xi_hat_wa13=[s33;cross(c3,s33)];
     
        WW=[ke_xi_hat_wa11,ke_xi_hat_wa12,ke_xi_hat_wa13,ke_xi_hat_wc11,ke_xi_hat_wc12,ke_xi_hat_wc13];
        LAMD=[ke_xi_hat_wa11'*ke_xi_hat_ta11,0,0,0,0,0;...
            0,ke_xi_hat_wa12'*ke_xi_hat_ta12,0,0,0,0;...
            0,0,ke_xi_hat_wa13'*ke_xi_hat_ta13,0,0,0;...
            0,0,0,ke_xi_hat_wc11'*ke_xi_hat_tc11,0,0;...
            0,0,0,0,ke_xi_hat_wc12'*ke_xi_hat_tc12,0;...
            0,0,0,0,0,ke_xi_hat_wc13'*ke_xi_hat_tc13];
        T_p=inv(WW')*LAMD;
        T_hp=[T_p,ke_xi_hat_ta14];
    
        T_1=[ke_xi_hat_ta11,ke_xi_hat_ta21,ke_xi_hat_ta31,ke_xi_hat_ta41,ke_xi_hat_ta51,ke_xi_hat_tc11];
        T_2=[ke_xi_hat_ta12,ke_xi_hat_ta22,ke_xi_hat_ta32,ke_xi_hat_ta42,ke_xi_hat_ta52,ke_xi_hat_tc12];
        T_3=[ke_xi_hat_ta13,ke_xi_hat_ta23,ke_xi_hat_ta33,ke_xi_hat_ta43,ke_xi_hat_ta53,ke_xi_hat_tc13];
        
        %%速度推导
        %%驱动约束速度
        d_theta_p=[mada_v1(ii),mada_v2(ii),mada_v3(ii),zeros(1,3)]';
        d_theta_hp=[mada_v1(ii),mada_v2(ii),mada_v3(ii),zeros(1,3),mada_v4(ii)]';
    
        %%末端速度
        ke_xi_tp=T_p*d_theta_p;
        ke_xi_thp=T_hp*d_theta_hp;
    
        %%各个关节的速度
        d_theta_1=inv(T_1)*T_p*d_theta_p;
        d_theta_2=inv(T_2)*T_p*d_theta_p;
        d_theta_3=inv(T_3)*T_p*d_theta_p;
          
        zT_a11=ke_xi_hat_ta11;
        zT_a21=[ke_xi_hat_ta11,ke_xi_hat_ta21];
        zT_a31=[ke_xi_hat_ta11,ke_xi_hat_ta21,ke_xi_hat_ta31];
        zT_a41=[ke_xi_hat_ta11,ke_xi_hat_ta21,ke_xi_hat_ta31,ke_xi_hat_ta41];
        zT_a51=[ke_xi_hat_ta11,ke_xi_hat_ta21,ke_xi_hat_ta31,ke_xi_hat_ta41,ke_xi_hat_ta51];
    
        zT_a12=ke_xi_hat_ta12;
        zT_a22=[ke_xi_hat_ta12,ke_xi_hat_ta22];
        zT_a32=[ke_xi_hat_ta12,ke_xi_hat_ta22,ke_xi_hat_ta32];
        zT_a42=[ke_xi_hat_ta12,ke_xi_hat_ta22,ke_xi_hat_ta32,ke_xi_hat_ta42];
        zT_a52=[ke_xi_hat_ta12,ke_xi_hat_ta22,ke_xi_hat_ta32,ke_xi_hat_ta42,ke_xi_hat_ta52];
    
        zT_a13=ke_xi_hat_ta13;
        zT_a23=[ke_xi_hat_ta13,ke_xi_hat_ta23];
        zT_a33=[ke_xi_hat_ta13,ke_xi_hat_ta23,ke_xi_hat_ta33];
        zT_a43=[ke_xi_hat_ta13,ke_xi_hat_ta23,ke_xi_hat_ta33,ke_xi_hat_ta43];
        zT_a53=[ke_xi_hat_ta13,ke_xi_hat_ta23,ke_xi_hat_ta33,ke_xi_hat_ta43,ke_xi_hat_ta53];
        
        %%各关节/构件关于P点速度旋量
        E11=[1 zeros(1,5)];
        T_a11=zT_a11*E11*inv(T_1)*T_p; 
        T_ah11=[T_a11,ke_xi_hat_ta14]; 
        ke_xi_t11=T_a11*d_theta_p;
        ke_xi_th11=T_ah11*d_theta_hp;
    
        E21=[eye(2,2) zeros(2,4)];
        T_a21=zT_a21*E21*inv(T_1)*T_p;
        T_ah21=[T_a21,ke_xi_hat_ta14]; 
        ke_xi_t21=T_a21*d_theta_p;
        ke_xi_th21=T_ah21*d_theta_hp;
    
        E31=[eye(3,3) zeros(3,3)];
        T_a31=zT_a31*E31*inv(T_1)*T_p;
        T_ah31=[T_a31,ke_xi_hat_ta14]; 
        ke_xi_t31=T_a31*d_theta_p;
        ke_xi_th31=T_ah31*d_theta_hp;
    
        E41=[eye(4,4) zeros(4,2)];
        T_a41=zT_a41*E41*inv(T_1)*T_p;
        T_ah41=[T_a41,ke_xi_hat_ta14]; 
        ke_xi_t41=T_a41*d_theta_p;
        ke_xi_th41=T_ah41*d_theta_hp;
    
    
        E51=[eye(5,5) zeros(5,1)];
        T_a51=zT_a51*E51*inv(T_1)*T_p;
        T_ah51=[T_a51,ke_xi_hat_ta14]; 
        ke_xi_t51=T_a51*d_theta_p;
        ke_xi_th51=T_ah51*d_theta_hp;
    
    
        E12=[1 zeros(1,5)];
        T_a12=zT_a12*E12*inv(T_2)*T_p;
        T_ah12=[T_a12,ke_xi_hat_ta14]; 
        ke_xi_t12=T_a12*d_theta_p;
        ke_xi_th12=T_ah12*d_theta_hp;
    
        E22=[eye(2,2) zeros(2,4)];
        T_a22=zT_a22*E22*inv(T_2)*T_p;
        T_ah22=[T_a22,ke_xi_hat_ta14]; 
        ke_xi_t22=T_a22*d_theta_p;
        ke_xi_th22=T_ah22*d_theta_hp;
    
        E32=[eye(3,3) zeros(3,3)];
        T_a32=zT_a32*E32*inv(T_2)*T_p;
        T_ah32=[T_a32,ke_xi_hat_ta14];
        ke_xi_t32=T_a32*d_theta_p;
        ke_xi_th32=T_ah32*d_theta_hp;
    
        E42=[eye(4,4) zeros(4,2)];
        T_a42=zT_a42*E42*inv(T_2)*T_p;
        T_ah42=[T_a42,ke_xi_hat_ta14];
        ke_xi_t42=T_a42*d_theta_p;
        ke_xi_th42=T_ah42*d_theta_hp;
    
        E52=[eye(5,5) zeros(5,1)];
        T_a52=zT_a52*E52*inv(T_2)*T_p;
        T_ah52=[T_a52,ke_xi_hat_ta14];
        ke_xi_t52=T_a52*d_theta_p;
        ke_xi_th52=T_ah52*d_theta_hp;
    
        E13=[1 zeros(1,5)];
        T_a13=zT_a13*E13*inv(T_3)*T_p;
        T_ah13=[T_a13,ke_xi_hat_ta14];
        ke_xi_t13=T_a13*d_theta_p;
        ke_xi_th13=T_ah13*d_theta_hp;
    
        E23=[eye(2,2) zeros(2,4)];
        T_a23=zT_a23*E23*inv(T_3)*T_p;
        T_ah23=[T_a23,ke_xi_hat_ta14];
        ke_xi_t23=T_a23*d_theta_p;
        ke_xi_th23=T_ah23*d_theta_hp;
    
        E33=[eye(3,3) zeros(3,3)];
        T_a33=zT_a33*E33*inv(T_3)*T_p;
        T_ah33=[T_a33,ke_xi_hat_ta14];
        ke_xi_t33=T_a33*d_theta_p;
        ke_xi_th33=T_ah33*d_theta_hp;
     
        E43=[eye(4,4) zeros(4,2)];
        T_a43=zT_a43*E43*inv(T_3)*T_p;
        T_ah43=[T_a43,ke_xi_hat_ta14];
        ke_xi_t43=T_a43*d_theta_p;
        ke_xi_th43=T_ah43*d_theta_hp;
    
        E53=[eye(5,5) zeros(5,1)];
        T_a53=zT_a53*E53*inv(T_3)*T_p;
        T_ah53=[T_a53,ke_xi_hat_ta14];
        ke_xi_t53=T_a53*d_theta_p;
        ke_xi_th53=T_ah53*d_theta_hp;
        
        T_ah14=[zeros(6,6),ke_xi_hat_ta14];
        ke_xi_th14=T_ah14*d_theta_hp;
      
        %%加速度推导
        J_a=[s31'/(s31'*s11),(cross(c1,s31)'/(s31'*s11));
            s32'/(s32'*s12),(cross(c2,s32)'/(s32'*s12));
            s33'/(s33'*s13),(cross(c3,s33)'/(s33'*s13))];
        J_c=[s21'/(l*s31'*s11),(cross(c1,s21)'/(l*s31'*s11));
            s22'/(l*s32'*s12),(cross(c2,s22)'/(l*s32'*s12));
            s23'/(l*s33'*s13),(cross(c3,s23)'/(l*s33'*s13))];
        J_p=[J_a;J_c];
    
        d_s31=d_theta_1(2)*cross(s21,s31);
        d_s32=d_theta_2(2)*cross(s22,s32);
        d_s33=d_theta_3(2)*cross(s23,s33);
    
        d_s21=0;d_s22=0;d_s23=0;
        d_s11=0;d_s12=0;d_s13=0;
    
        d_c1=cross(ke_xi_tp(4:6),c1);
        d_c2=cross(ke_xi_tp(4:6),c2);
        d_c3=cross(ke_xi_tp(4:6),c3);
    
    
        Omg41=d_theta_1(2)*s21+d_theta_1(3)*s31;
        Omg42=d_theta_2(2)*s22+d_theta_2(3)*s32;
        Omg43=d_theta_3(2)*s21+d_theta_3(3)*s33;
        d_s41=cross(Omg41,s41);
        d_s42=cross(Omg42,s42);
        d_s43=cross(Omg43,s43);
    
        Omg51=d_theta_1(2)*s21+d_theta_1(3)*s31+d_theta_1(4)*s41;
        Omg52=d_theta_2(2)*s22+d_theta_2(3)*s32+d_theta_2(4)*s42;
        Omg53=d_theta_3(2)*s21+d_theta_3(3)*s33+d_theta_3(4)*s43;
        d_s51=cross(Omg51,s51);
        d_s52=cross(Omg52,s52);
        d_s53=cross(Omg53,s53);
    
        d_Ja=[(d_s31'*(s31'*s11)-s31'*(d_s31'*s11))/((s31'*s11)^2),((cross(d_c1,s31)+cross(c1,d_s31))'*(s31'*s11)-(cross(c1,s31)'*(d_s31'*s11)))/((s31'*s11)^2);
            (d_s32'*(s32'*s12)-s32'*(d_s32'*s12))/((s32'*s12)^2),((cross(d_c2,s32)+cross(c2,d_s32))'*(s32'*s12)-(cross(c2,s32)'*(d_s32'*s12)))/((s32'*s12)^2);
            (d_s33'*(s33'*s13)-s33'*(d_s33'*s13))/((s33'*s13)^2),((cross(d_c3,s33)+cross(c3,d_s33))'*(s33'*s13)-(cross(c3,s33)'*(d_s33'*s13)))/((s33'*s13)^2)];
        d_Jc=[zeros(1,3),((l*(cross(d_c1,s21)')*(s31'*s11)-l*cross(c1,s21)'*(d_s31'*s11)))/((l*s31'*s11)^2);
            zeros(1,3),((l*(cross(d_c2,s22)')*(s32'*s12)-l*cross(c2,s22)'*(d_s32'*s12)))/((l*s32'*s12)^2);
            zeros(1,3),((l*(cross(d_c3,s23)')*(s33'*s13)-l*cross(c3,s23)'*(d_s33'*s13)))/((l*s33'*s13)^2)];
        d_Jp=[d_Ja;d_Jc];
    
        %%验证d_Jp
        tantheta21=abs(cross(s31,s11))/(s31'*s11);
        sectheta21=1/(s31'*s11);
        costheta21=s31'*s11;
        dctheta21=d_theta_1(2)*tantheta21*sectheta21;
            
        tantheta22=abs(cross(s32,s12))/(s32'*s12);
        sectheta22=1/(s32'*s12);
        costheta22=s32'*s12;
        dctheta22=d_theta_2(2)*tantheta22*sectheta22;
        
        tantheta23=abs(cross(s33,s13))/(s33'*s13);
        sectheta23=1/(s33'*s13);
        costheta23=s33'*s13;
        dctheta23=d_theta_3(2)*tantheta23*sectheta23;
    
        d_Ja1=[d_s31'/(s31'*s11)+s31'*dctheta21,(cross(d_c1,s31)+cross(d_c1,d_s31))'/costheta21+(cross(c1,s31)'*dctheta21);
            d_s32'/(s32'*s12)+s32'*dctheta22,(cross(d_c2,s32)+cross(d_c2,d_s32))'/costheta22+(cross(c2,s32)'*dctheta22);
            d_s33'/(s33'*s13)+s33'*dctheta23,(cross(d_c3,s33)+cross(d_c3,d_s33))'/costheta23+(cross(c3,s33)'*dctheta23)];
    
        d_Jc1=[zeros(1,3),cross(d_c1,s21)'/l*costheta21+(cross(c1,s31)'*dctheta21)/l;
            zeros(1,3),cross(d_c2,s22)'/l*costheta22+(cross(c2,s32)'*dctheta22)/l;
            zeros(1,3),cross(d_c3,s23)'/l*costheta23+(cross(c3,s33)'*dctheta23)/l];
        d_JP1=[d_Ja1;d_Jc1];
        
        %%驱动约束关节加速度
        dd_theta_p=[mada_a1(ii),mada_a2(ii),mada_a3(ii),zeros(1,3)]';
        dd_theta_hp=[mada_a1(ii),mada_a2(ii),mada_a3(ii),zeros(1,3),mada_a4(ii)]';
        
        %%末端加速度
        d_Tp=-T_p*d_Jp*T_p;
        d_Thp=[d_Tp,zeros(6,1)];
        ke_xi_ap=d_Tp*d_theta_p+T_p*dd_theta_p;
        ke_xi_ahp=T_hp*dd_theta_hp+d_Thp*d_theta_hp;
    
        %%
            
        ke_xi_hat_ta11x=[Anti_Mat(ke_xi_hat_ta11(4),ke_xi_hat_ta11(5),ke_xi_hat_ta11(6)),Anti_Mat(ke_xi_hat_ta11(1),ke_xi_hat_ta11(2),ke_xi_hat_ta11(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta11(4),ke_xi_hat_ta11(5),ke_xi_hat_ta11(6))];
        ke_xi_hat_ta21x=[Anti_Mat(ke_xi_hat_ta21(4),ke_xi_hat_ta21(5),ke_xi_hat_ta21(6)),Anti_Mat(ke_xi_hat_ta21(1),ke_xi_hat_ta21(2),ke_xi_hat_ta21(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta21(4),ke_xi_hat_ta21(5),ke_xi_hat_ta21(6))];
        ke_xi_hat_ta31x=[Anti_Mat(ke_xi_hat_ta31(4),ke_xi_hat_ta31(5),ke_xi_hat_ta31(6)),Anti_Mat(ke_xi_hat_ta31(1),ke_xi_hat_ta31(2),ke_xi_hat_ta31(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta31(4),ke_xi_hat_ta31(5),ke_xi_hat_ta31(6))];
        ke_xi_hat_ta41x=[Anti_Mat(ke_xi_hat_ta41(4),ke_xi_hat_ta41(5),ke_xi_hat_ta41(6)),Anti_Mat(ke_xi_hat_ta41(1),ke_xi_hat_ta41(2),ke_xi_hat_ta41(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta41(4),ke_xi_hat_ta41(5),ke_xi_hat_ta41(6))];
        ke_xi_hat_ta51x=[Anti_Mat(ke_xi_hat_ta51(4),ke_xi_hat_ta51(5),ke_xi_hat_ta51(6)),Anti_Mat(ke_xi_hat_ta51(1),ke_xi_hat_ta51(2),ke_xi_hat_ta51(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta51(4),ke_xi_hat_ta51(5),ke_xi_hat_ta51(6))];
        ke_xi_hat_tc11x=[Anti_Mat(ke_xi_hat_tc11(4),ke_xi_hat_tc11(5),ke_xi_hat_tc11(6)),Anti_Mat(ke_xi_hat_tc11(1),ke_xi_hat_tc11(2),ke_xi_hat_tc11(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_tc11(4),ke_xi_hat_tc11(5),ke_xi_hat_tc11(6))];        
                
        ke_xi_hat_ta12x=[Anti_Mat(ke_xi_hat_ta12(4),ke_xi_hat_ta12(5),ke_xi_hat_ta12(6)),Anti_Mat(ke_xi_hat_ta12(1),ke_xi_hat_ta12(2),ke_xi_hat_ta12(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta12(4),ke_xi_hat_ta12(5),ke_xi_hat_ta12(6))];
        ke_xi_hat_ta22x=[Anti_Mat(ke_xi_hat_ta22(4),ke_xi_hat_ta22(5),ke_xi_hat_ta22(6)),Anti_Mat(ke_xi_hat_ta22(1),ke_xi_hat_ta22(2),ke_xi_hat_ta22(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta22(4),ke_xi_hat_ta22(5),ke_xi_hat_ta22(6))];
        ke_xi_hat_ta32x=[Anti_Mat(ke_xi_hat_ta32(4),ke_xi_hat_ta32(5),ke_xi_hat_ta32(6)),Anti_Mat(ke_xi_hat_ta32(1),ke_xi_hat_ta32(2),ke_xi_hat_ta32(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta32(4),ke_xi_hat_ta32(5),ke_xi_hat_ta32(6))];
        ke_xi_hat_ta42x=[Anti_Mat(ke_xi_hat_ta42(4),ke_xi_hat_ta42(5),ke_xi_hat_ta42(6)),Anti_Mat(ke_xi_hat_ta42(1),ke_xi_hat_ta42(2),ke_xi_hat_ta42(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta42(4),ke_xi_hat_ta42(5),ke_xi_hat_ta42(6))];
        ke_xi_hat_ta52x=[Anti_Mat(ke_xi_hat_ta52(4),ke_xi_hat_ta52(5),ke_xi_hat_ta52(6)),Anti_Mat(ke_xi_hat_ta52(1),ke_xi_hat_ta52(2),ke_xi_hat_ta52(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta52(4),ke_xi_hat_ta52(5),ke_xi_hat_ta52(6))];
        ke_xi_hat_tc12x=[Anti_Mat(ke_xi_hat_tc12(4),ke_xi_hat_tc12(5),ke_xi_hat_tc12(6)),Anti_Mat(ke_xi_hat_tc12(1),ke_xi_hat_tc12(2),ke_xi_hat_tc12(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_tc12(4),ke_xi_hat_tc12(5),ke_xi_hat_tc12(6))];
                
        ke_xi_hat_ta13x=[Anti_Mat(ke_xi_hat_ta13(4),ke_xi_hat_ta13(5),ke_xi_hat_ta13(6)),Anti_Mat(ke_xi_hat_ta13(1),ke_xi_hat_ta13(2),ke_xi_hat_ta13(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta13(4),ke_xi_hat_ta13(5),ke_xi_hat_ta13(6))];
        ke_xi_hat_ta23x=[Anti_Mat(ke_xi_hat_ta23(4),ke_xi_hat_ta23(5),ke_xi_hat_ta23(6)),Anti_Mat(ke_xi_hat_ta23(1),ke_xi_hat_ta23(2),ke_xi_hat_ta23(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta23(4),ke_xi_hat_ta23(5),ke_xi_hat_ta23(6))];
        ke_xi_hat_ta33x=[Anti_Mat(ke_xi_hat_ta33(4),ke_xi_hat_ta33(5),ke_xi_hat_ta33(6)),Anti_Mat(ke_xi_hat_ta33(1),ke_xi_hat_ta33(2),ke_xi_hat_ta33(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta33(4),ke_xi_hat_ta33(5),ke_xi_hat_ta33(6))];
        ke_xi_hat_ta43x=[Anti_Mat(ke_xi_hat_ta43(4),ke_xi_hat_ta43(5),ke_xi_hat_ta43(6)),Anti_Mat(ke_xi_hat_ta43(1),ke_xi_hat_ta43(2),ke_xi_hat_ta43(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta43(4),ke_xi_hat_ta43(5),ke_xi_hat_ta43(6))];
        ke_xi_hat_ta53x=[Anti_Mat(ke_xi_hat_ta53(4),ke_xi_hat_ta53(5),ke_xi_hat_ta53(6)),Anti_Mat(ke_xi_hat_ta53(1),ke_xi_hat_ta53(2),ke_xi_hat_ta53(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_ta53(4),ke_xi_hat_ta53(5),ke_xi_hat_ta53(6))];
        ke_xi_hat_tc13x=[Anti_Mat(ke_xi_hat_tc13(4),ke_xi_hat_tc13(5),ke_xi_hat_tc13(6)),Anti_Mat(ke_xi_hat_tc13(1),ke_xi_hat_tc13(2),ke_xi_hat_tc13(3));
                    zeros(3,3),Anti_Mat(ke_xi_hat_tc13(4),ke_xi_hat_tc13(5),ke_xi_hat_tc13(6))];
    
      
        d_T1_co1=zeros(6,1);
        d_T1_co2=[cross((d_c1-l*d_s31),s21);zeros(3,1)];
        d_T1_co3=[cross(d_c1,s31)+cross(c1,d_s31);d_s31];
        d_T1_co4=[cross(d_c1,s41)+cross(c1,d_s41);d_s41];
        d_T1_co5=[cross(d_c1,s51)+cross(c1,d_s51);d_s51];
        d_T1_co6=[cross((d_c1-l*d_s31),n11);zeros(3,1)];
        d_T1=[d_T1_co1,d_T1_co2,d_T1_co3,d_T1_co4,d_T1_co5,d_T1_co6];
    
        d_T2_co1=zeros(6,1);
        d_T2_co2=[cross((d_c2-l*d_s32),s22);zeros(3,1)];
        d_T2_co3=[cross(d_c2,s32)+cross(c2,d_s32);d_s32];
        d_T2_co4=[cross(d_c2,s42)+cross(c2,d_s42);d_s42];
        d_T2_co5=[cross(d_c2,s52)+cross(c2,d_s52);d_s52];
        d_T2_co6=[cross((d_c2-l*d_s32),n12);zeros(3,1)];
        d_T2=[d_T2_co1,d_T2_co2,d_T2_co3,d_T2_co4,d_T2_co5,d_T2_co6];
    
    
        d_T3_co1=zeros(6,1);
        d_T3_co2=[cross((d_c3-l*d_s33),s23);zeros(3,1)];
        d_T3_co3=[cross(d_c3,s33)+cross(c3,d_s33);d_s33];
        d_T3_co4=[cross(d_c3,s43)+cross(c3,d_s43);d_s43];
        d_T3_co5=[cross(d_c3,s53)+cross(c3,d_s53);d_s53];
        d_T3_co6=[cross((d_c3-l*d_s33),n13);zeros(3,1)];
        d_T3=[d_T3_co1,d_T3_co2,d_T3_co3,d_T3_co4,d_T3_co5,d_T3_co6];
    
    
        %%这里有点问题d_Ta11求的不对
        dn_T1=-inv(T_1)*d_T1*inv(T_1);
        dn_T2=-inv(T_2)*d_T2*inv(T_2);
        dn_T3=-inv(T_3)*d_T3*inv(T_3);
        
        d_zTa11=zeros(6,1);
        d_Ta11=d_zTa11*E11*inv(T_1)*T_p+zT_a11*E11*dn_T1*T_p+zT_a11*E11*inv(T_1)*d_Tp;
        d_Tah11=[d_Ta11,zeros(6,1)];
    
        d_zTa21=[d_T1_co1,d_T1_co2];
        d_Ta21=d_zTa21*E21*inv(T_1)*T_p+zT_a21*E21*dn_T1*T_p+zT_a21*E21*inv(T_1)*d_Tp;
        d_Tah21=[d_Ta21,zeros(6,1)];
    
        d_zTa31=[d_T1_co1,d_T1_co2,d_T1_co3];
        d_Ta31=d_zTa31*E31*inv(T_1)*T_p+zT_a31*E31*dn_T1*T_p+zT_a31*E31*inv(T_1)*d_Tp;
        d_Tah31=[d_Ta31,zeros(6,1)];
    
        d_zTa41=[d_T1_co1,d_T1_co2,d_T1_co3,d_T1_co4];
        d_Ta41=d_zTa41*E41*inv(T_1)*T_p+zT_a41*E41*dn_T1*T_p+zT_a41*E41*inv(T_1)*d_Tp;
        d_Tah41=[d_Ta41,zeros(6,1)];
    
        d_zTa51=[d_T1_co1,d_T1_co2,d_T1_co3,d_T1_co4,d_T1_co5];
        d_Ta51=d_zTa51*E51*inv(T_1)*T_p+zT_a51*E51*dn_T1*T_p+zT_a51*E51*inv(T_1)*d_Tp;
        d_Tah51=[d_Ta51,zeros(6,1)];
    
    
        d_zTa12=zeros(6,1);
        d_Ta12=d_zTa12*E12*inv(T_2)*T_p+zT_a12*E12*dn_T2*T_p+zT_a12*E12*inv(T_2)*d_Tp;
        d_Tah12=[d_Ta12,zeros(6,1)];
    
        d_zTa22=[d_T2_co1,d_T2_co2];
        d_Ta22=d_zTa22*E22*inv(T_2)*T_p+zT_a22*E22*dn_T2*T_p+zT_a22*E22*inv(T_2)*d_Tp;
        d_Tah22=[d_Ta22,zeros(6,1)];
    
        d_zTa32=[d_T2_co1,d_T2_co2,d_T2_co3];
        d_Ta32=d_zTa32*E32*inv(T_2)*T_p+zT_a32*E32*dn_T2*T_p+zT_a32*E32*inv(T_2)*d_Tp;
        d_Tah32=[d_Ta32,zeros(6,1)];
    
        d_zTa42=[d_T2_co1,d_T2_co2,d_T2_co3,d_T2_co4];
        d_Ta42=d_zTa42*E42*inv(T_2)*T_p+zT_a42*E42*dn_T2*T_p+zT_a42*E42*inv(T_2)*d_Tp;
        d_Tah42=[d_Ta42,zeros(6,1)];
    
        d_zTa52=[d_T2_co1,d_T2_co2,d_T2_co3,d_T2_co4,d_T2_co5];
        d_Ta52=d_zTa52*E52*inv(T_2)*T_p+zT_a52*E52*dn_T2*T_p+zT_a52*E52*inv(T_2)*d_Tp; 
        d_Tah52=[d_Ta52,zeros(6,1)];
    
    
        d_zTa13=zeros(6,1);
        d_Ta13=d_zTa13*E13*inv(T_3)*T_p+zT_a13*E13*dn_T3*T_p+zT_a13*E13*inv(T_3)*d_Tp;
        d_Tah13=[d_Ta13,zeros(6,1)];
    
        d_zTa23=[d_T3_co1,d_T3_co2];
        d_Ta23=d_zTa23*E23*inv(T_3)*T_p+zT_a23*E23*dn_T3*T_p+zT_a23*E23*inv(T_3)*d_Tp;
        d_Tah23=[d_Ta23,zeros(6,1)];
    
        d_zTa33=[d_T3_co1,d_T3_co2,d_T3_co3];
        d_Ta33=d_zTa33*E33*inv(T_3)*T_p+zT_a33*E33*dn_T3*T_p+zT_a33*E33*inv(T_3)*d_Tp;
        d_Tah33=[d_Ta33,zeros(6,1)];
    
        d_zTa43=[d_T3_co1,d_T3_co2,d_T3_co3,d_T3_co4];
        d_Ta43=d_zTa43*E43*inv(T_3)*T_p+zT_a43*E43*dn_T3*T_p+zT_a43*E43*inv(T_3)*d_Tp;
        d_Tah43=[d_Ta43,zeros(6,1)];
    
        d_zTa53=[d_T3_co1,d_T3_co2,d_T3_co3,d_T3_co4,d_T3_co5];
        d_Ta53=d_zTa53*E53*inv(T_3)*T_p+zT_a53*E53*dn_T3*T_p+zT_a53*E53*inv(T_3)*d_Tp; 
        d_Tah53=[d_Ta53,zeros(6,1)];
    
        ke_xi_a11=T_a11*dd_theta_p+d_Ta11*d_theta_p;
        ke_xi_a21=T_a21*dd_theta_p+d_Ta21*d_theta_p;
        ke_xi_a31=T_a31*dd_theta_p+d_Ta31*d_theta_p;
        ke_xi_a41=T_a41*dd_theta_p+d_Ta41*d_theta_p;
        ke_xi_a51=T_a51*dd_theta_p+d_Ta51*d_theta_p;
    
        ke_xi_a12=T_a12*dd_theta_p+d_Ta12*d_theta_p;
        ke_xi_a22=T_a22*dd_theta_p+d_Ta22*d_theta_p;
        ke_xi_a32=T_a32*dd_theta_p+d_Ta32*d_theta_p;
        ke_xi_a42=T_a42*dd_theta_p+d_Ta42*d_theta_p;
        ke_xi_a52=T_a52*dd_theta_p+d_Ta52*d_theta_p;
    
        ke_xi_a13=T_a13*dd_theta_p+d_Ta13*d_theta_p;
        ke_xi_a23=T_a23*dd_theta_p+d_Ta23*d_theta_p;
        ke_xi_a33=T_a33*dd_theta_p+d_Ta33*d_theta_p;
        ke_xi_a43=T_a43*dd_theta_p+d_Ta43*d_theta_p;
        ke_xi_a53=T_a53*dd_theta_p+d_Ta53*d_theta_p;
    
    
        ke_xi_ah11=T_ah11*dd_theta_hp+d_Tah11*d_theta_hp;
        ke_xi_ah21=T_ah21*dd_theta_hp+d_Tah21*d_theta_hp;
        ke_xi_ah31=T_ah31*dd_theta_hp+d_Tah31*d_theta_hp;
        ke_xi_ah41=T_ah41*dd_theta_hp+d_Tah41*d_theta_hp;
        ke_xi_ah51=T_ah51*dd_theta_hp+d_Tah51*d_theta_hp;
    
        ke_xi_ah12=T_ah12*dd_theta_hp+d_Tah12*d_theta_hp;
        ke_xi_ah22=T_ah22*dd_theta_hp+d_Tah22*d_theta_hp;
        ke_xi_ah32=T_ah32*dd_theta_hp+d_Tah32*d_theta_hp;
        ke_xi_ah42=T_ah42*dd_theta_hp+d_Tah42*d_theta_hp;
        ke_xi_ah52=T_ah52*dd_theta_hp+d_Tah52*d_theta_hp;
    
        ke_xi_ah13=T_ah13*dd_theta_hp+d_Tah13*d_theta_hp;
        ke_xi_ah23=T_ah23*dd_theta_hp+d_Tah23*d_theta_hp;
        ke_xi_ah33=T_ah33*dd_theta_hp+d_Tah33*d_theta_hp;
        ke_xi_ah43=T_ah43*dd_theta_hp+d_Tah43*d_theta_hp;
        ke_xi_ah53=T_ah53*dd_theta_hp+d_Tah53*d_theta_hp;
    
       %%%%%%刚体动力学
        ke_xi_t11x=[Anti_Mat(ke_xi_t11(4),ke_xi_t11(5),ke_xi_t11(6)),Anti_Mat(ke_xi_t11(1),ke_xi_t11(2),ke_xi_t11(3));
                    zeros(3,3),Anti_Mat(ke_xi_t11(4),ke_xi_t11(5),ke_xi_t11(6))];
        ke_xi_t21x=[Anti_Mat(ke_xi_t21(4),ke_xi_t21(5),ke_xi_t21(6)),Anti_Mat(ke_xi_t21(1),ke_xi_t21(2),ke_xi_t21(3));
                    zeros(3,3),Anti_Mat(ke_xi_t21(4),ke_xi_t21(5),ke_xi_t21(6))];
    
        ke_xi_t12x=[Anti_Mat(ke_xi_t12(4),ke_xi_t12(5),ke_xi_t12(6)),Anti_Mat(ke_xi_t12(1),ke_xi_t12(2),ke_xi_t12(3));
                    zeros(3,3),Anti_Mat(ke_xi_t12(4),ke_xi_t12(5),ke_xi_t12(6))];
        ke_xi_t22x=[Anti_Mat(ke_xi_t22(4),ke_xi_t22(5),ke_xi_t22(6)),Anti_Mat(ke_xi_t22(1),ke_xi_t22(2),ke_xi_t22(3));
                    zeros(3,3),Anti_Mat(ke_xi_t22(4),ke_xi_t22(5),ke_xi_t22(6))];
    
        ke_xi_t13x=[Anti_Mat(ke_xi_t13(4),ke_xi_t13(5),ke_xi_t13(6)),Anti_Mat(ke_xi_t13(1),ke_xi_t13(2),ke_xi_t13(3));
                    zeros(3,3),Anti_Mat(ke_xi_t13(4),ke_xi_t13(5),ke_xi_t13(6))];
        ke_xi_t23x=[Anti_Mat(ke_xi_t23(4),ke_xi_t23(5),ke_xi_t23(6)),Anti_Mat(ke_xi_t23(1),ke_xi_t23(2),ke_xi_t23(3));
                    zeros(3,3),Anti_Mat(ke_xi_t23(4),ke_xi_t23(5),ke_xi_t23(6))];
    
        ke_xi_tpx=[Anti_Mat(ke_xi_tp(4),ke_xi_tp(5),ke_xi_tp(6)),Anti_Mat(ke_xi_tp(1),ke_xi_tp(2),ke_xi_tp(3));
                    zeros(3,3),Anti_Mat(ke_xi_tp(4),ke_xi_tp(5),ke_xi_tp(6))];
    
    
        ke_xi_th11x=[Anti_Mat(ke_xi_th11(4),ke_xi_th11(5),ke_xi_th11(6)),Anti_Mat(ke_xi_th11(1),ke_xi_th11(2),ke_xi_th11(3));
                    zeros(3,3),Anti_Mat(ke_xi_th11(4),ke_xi_th11(5),ke_xi_th11(6))];
        ke_xi_th21x=[Anti_Mat(ke_xi_th21(4),ke_xi_th21(5),ke_xi_th21(6)),Anti_Mat(ke_xi_th21(1),ke_xi_th21(2),ke_xi_th21(3));
                    zeros(3,3),Anti_Mat(ke_xi_th21(4),ke_xi_th21(5),ke_xi_th21(6))];
    
        ke_xi_th12x=[Anti_Mat(ke_xi_th12(4),ke_xi_th12(5),ke_xi_th12(6)),Anti_Mat(ke_xi_th12(1),ke_xi_th12(2),ke_xi_th12(3));
                    zeros(3,3),Anti_Mat(ke_xi_th12(4),ke_xi_th12(5),ke_xi_th12(6))];
        ke_xi_th22x=[Anti_Mat(ke_xi_th22(4),ke_xi_th22(5),ke_xi_th22(6)),Anti_Mat(ke_xi_th22(1),ke_xi_th22(2),ke_xi_th22(3));
                    zeros(3,3),Anti_Mat(ke_xi_th22(4),ke_xi_th22(5),ke_xi_th22(6))];
    
        ke_xi_th13x=[Anti_Mat(ke_xi_th13(4),ke_xi_th13(5),ke_xi_th13(6)),Anti_Mat(ke_xi_th13(1),ke_xi_th13(2),ke_xi_th13(3));
                    zeros(3,3),Anti_Mat(ke_xi_th13(4),ke_xi_th13(5),ke_xi_th13(6))];
        ke_xi_th23x=[Anti_Mat(ke_xi_th23(4),ke_xi_th23(5),ke_xi_th23(6)),Anti_Mat(ke_xi_th23(1),ke_xi_th23(2),ke_xi_th23(3));
                    zeros(3,3),Anti_Mat(ke_xi_th23(4),ke_xi_th23(5),ke_xi_th23(6))];
    
        ke_xi_thpx=[Anti_Mat(ke_xi_thp(4),ke_xi_thp(5),ke_xi_thp(6)),Anti_Mat(ke_xi_thp(1),ke_xi_thp(2),ke_xi_thp(3));
                    zeros(3,3),Anti_Mat(ke_xi_thp(4),ke_xi_thp(5),ke_xi_thp(6))];
    
        ke_xi_th14x=[Anti_Mat(ke_xi_th14(4),ke_xi_th14(5),ke_xi_th14(6)),Anti_Mat(ke_xi_th14(1),ke_xi_th14(2),ke_xi_th14(3));
                    zeros(3,3),Anti_Mat(ke_xi_th14(4),ke_xi_th14(5),ke_xi_th14(6))];
        %%(位置没有错误
        r_PC11=b1+q1*s11+R11*q_C1i-rp;
        r_PC21=b1+q1*s11+R21*q_C2i-rp;
    
        r_PC12=b2+q2*s12+R12*q_C1i-rp;
        r_PC22=b2+q2*s12+R22*q_C2i-rp;
    
        r_PC13=b3+q3*s13+R13*q_C1i-rp;
        r_PC23=b3+q3*s13+R23*q_C2i-rp;
    
        r_PCD=R*r_PCd;
    
        r_PC11x=Anti_Mat(r_PC11(1),r_PC11(2),r_PC11(3));
        r_PC21x=Anti_Mat(r_PC21(1),r_PC21(2),r_PC21(3));
    
        r_PC12x=Anti_Mat(r_PC12(1),r_PC12(2),r_PC12(3));
        r_PC22x=Anti_Mat(r_PC22(1),r_PC22(2),r_PC22(3));
    
        r_PC13x=Anti_Mat(r_PC13(1),r_PC13(2),r_PC13(3));
        r_PC23x=Anti_Mat(r_PC23(1),r_PC23(2),r_PC23(3));
    
        r_PCdx=Anti_Mat(r_PCD(1),r_PCD(2),r_PCD(3));
    
        %%位置没有错误)
    
        M11=[m1i*eye(3,3),m1i*r_PC11x';m1i*r_PC11x,R11*I_C1i*R11'+m1i*(r_PC11x*(r_PC11x'))];
        M21=[m2i*eye(3,3),m2i*r_PC21x';m2i*r_PC21x,R21*I_C2i*R21'+m2i*(r_PC21x*(r_PC21x'))];
    
        M12=[m1i*eye(3,3),m1i*r_PC12x';m1i*r_PC12x,R12*I_C1i*R12'+m1i*(r_PC12x*(r_PC12x'))];
        M22=[m2i*eye(3,3),m2i*r_PC22x';m2i*r_PC22x,R22*I_C2i*R22'+m2i*(r_PC22x*(r_PC22x'))];
    
        M13=[m1i*eye(3,3),m1i*r_PC13x';m1i*r_PC13x,R13*I_C1i*R13'+m1i*(r_PC13x*(r_PC13x'))];
        M23=[m2i*eye(3,3),m2i*r_PC23x';m2i*r_PC23x,R23*I_C2i*R23'+m2i*(r_PC23x*(r_PC23x'))];
    
        Md=[md*eye(3,3),md*r_PCdx';md*r_PCdx,R*I_Cd*R'+md*(r_PCdx*(r_PCdx'))];
    
        M14=[m14*eye(3,3),zeros(3,3);zeros(3,3),zeros(3,3)];
    
        %%
    
        % M=(T_a11'*M11*T_a11+T_a21'*M21*T_a21)+(T_a12'*M12*T_a12+T_a22'*M22*T_a22)+(T_a13'*M13*T_a13+T_a23'*M23*T_a23)+T_p'*Md*T_p;
        % H=T_a11'*(M11*d_Ta11-ke_xi_t11x'*M11*T_a11)+T_a21'*(M21*d_Ta21-ke_xi_t21x'*M21*T_a21)+...
        %     T_a12'*(M12*d_Ta12-ke_xi_t12x'*M12*T_a12)+T_a22'*(M22*d_Ta22-ke_xi_t22x'*M22*T_a22)+...
        %     T_a13'*(M13*d_Ta13-ke_xi_t13x'*M13*T_a13)+T_a23'*(M23*d_Ta23-ke_xi_t23x'*M23*T_a23)-T_p'*Md*T_p*d_Jp*T_p-T_p'*ke_xi_tpx'*Md*T_p;
        % G=-(T_a11'*M11*g+T_a21'*M21*g)-(T_a12'*M12*g+T_a22'*M22*g)-(T_a13'*M13*g+T_a23'*M23*g)-T_p'*Md*g;
        % Tao(:,ii)=M*dd_theta_p+H*d_theta_p+G;
    
        M=(T_ah11'*M11*T_ah11+T_ah21'*M21*T_ah21)+(T_ah12'*M12*T_ah12+T_ah22'*M22*T_ah22)+(T_ah13'*M13*T_ah13+T_ah23'*M23*T_ah23)+T_hp'*Md*T_hp+T_ah14'*M14*T_ah14+diag([(2*pi/p)^2*Is, (2*pi/p)^2*Is, (2*pi/p)^2*Is, 0, 0, 0, (2*pi/p)^2]*Is);
        H=T_ah11'*(M11*d_Tah11-ke_xi_th11x'*M11*T_ah11)+T_ah21'*(M21*d_Tah21-ke_xi_th21x'*M21*T_ah21)+...
            T_ah12'*(M12*d_Tah12-ke_xi_th12x'*M12*T_ah12)+T_ah22'*(M22*d_Tah22-ke_xi_th22x'*M22*T_ah22)+...
            T_ah13'*(M13*d_Tah13-ke_xi_th13x'*M13*T_ah13)+T_ah23'*(M23*d_Tah23-ke_xi_th23x'*M23*T_ah23)+T_hp'*Md*d_Thp-T_hp'*ke_xi_thpx'*Md*T_hp-T_ah14'*ke_xi_th14x*M14*T_ah14;
        G=-(T_ah11'*M11*g+T_ah21'*M21*g)-(T_ah12'*M12*g+T_ah22'*M22*g)-(T_ah13'*M13*g+T_ah23'*M23*g)-T_hp'*Md*g-T_ah14'*M14*g;
    
        % Tao(:,ii)=M*dd_theta_hp+H*d_theta_hp+G;%%末端不加力的情况下
        Tao(:,ii)=M*dd_theta_hp+H*d_theta_hp+G-T_hp'*TaoL;%%末端加力的情况下
    
    end
    Tao_4 = Tao(7,:); % 模型计算的结果
    Tao_4 = [Tao_4(1), Tao_4, Tao_4(end)]'; % 前后各加一个元素    
    % 模型预测值
    f_friction = friction_model(p_fri, Data_fri);
    f_disturb = disturbance_model_cluster(q);
    f_pred = f_friction  + Tao_4;%%%%%(这里就是因为实际动力学参数不准的问题)
    % 残差计算（实际力 - 模型预测力）
    res = force_linear - f_pred;

    % 可视化拟合效果
    figure(j);
    plot(force_linear, 'b', 'DisplayName', '原始力'); hold on;
    plot(f_pred, 'r', 'DisplayName', '拟合值');
    title(sprintf('对比'));
    xlabel('位置 q4 (m)'); ylabel('力 (N)');
    legend; grid on;

    figure(j+3);
    plot(dq, 'b', 'DisplayName', '速度'); hold on;
    plot(f_friction, 'r', 'DisplayName', '摩擦力拟合值');hold on;
    plot(Tao_4, 'r', 'DisplayName', '动力学模型计算值');hold on;
    legend; grid on;

    figure(j+4);
    plot(dq, 'b', 'DisplayName', '速度'); 
    legend; grid on;


    % ---------- 计算 RMSE 和 相对 RMSE ----------
    rmse = sqrt(mean(res.^2));                           % 绝对均方根误差
    force_range = max(abs(force_linear));                % 力信号最大幅值
    rel_rmse = rmse / force_range * 100;                 % 相对误差百分比
    
    rmse_list(end+1) = rel_rmse;                         % 存相对误差（%）
    fprintf('数据组 %d 的 rRMSE = %.2f %% （绝对RMSE = %.4f N，最大力 = %.2f N）\n', ...
            j, rel_rmse, rmse, force_range);

    disp('===================================');
    disp('所有数据组的 相对均方根误差 rRMSE（单位：%）：');
    disp(rmse_list);
    fprintf('整体平均 rRMSE = %.2f %%\n', mean(rmse_list));
    disp('===================================');

end

