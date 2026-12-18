function mpc_quadcopter_tenscalc(folder, nSteps)
% Reference results of TensCalc's examples/mpcmhe/mpc_quadcopter.m, for examples/mpc_quadcopter.py.
%
% The MATLAB example without its prompt and its plots: the same solver (cmex2optimizeCS, T = 100,
% dynamics through tsDerivative and tsDerivative2, bounds on the thrust and the altitude), the same
% data and starting points (a cubic spline at each step), and nSteps steps of the MPC loop (150 in
% the example). With TensCalc, FunParTools and CmexTools on MATLAB's path:
%
%    matlab -sd <folder> -batch "addpath('<repo>/benchmarks'); mpc_quadcopter_tenscalc('.', 150)"
%
% The generated solver goes to the current folder. The history goes to
% folder/mpc_quadcopter_tenscalc.mat: for each step, the initial position pinit and velocity vinit,
% the first control u of the solution (the example stores the starting point's instead), the cost
% J, the status and the number of iterations; and the outputs of the first solve (u1, p1, J1,
% iter1).

if nargin < 2
    nSteps = 150;
end
T = 100;

Tcalculus.clear();
Tvariable Ts [];
Tvariable p [3,T];
Tvariable u [3,T];
Tvariable pinit [3,1];
Tvariable vinit [3,1];
Tvariable b_drag [];
g = Tconstant([0;0;9.8],[3,1]);
Tvariable min_thrust [];
Tvariable max_thrust [];
Tvariable min_altitude [];
v = tsDerivative(p,Ts);
a = tsDerivative2(p,Ts);
dynamics = {
    a==-b_drag*v+repmat(g,[1,T])+u;
    p(:,1)==pinit;
    v(:,1)==vinit;
           };
m_thrust = sqrt(sum(u.^2,1));
R_ib3 = u./repmat(reshape(m_thrust,[1,T]),[3,1]);
R_ib2 = tsCross(R_ib3,[Tzeros(2,T);Tones(1,T)]);
R_ib1 = tsCross(R_ib2,R_ib3);
Tvariable positive2 [T];
constraints = {
    m_thrust>=min_thrust;
    max_thrust-m_thrust==positive2;positive2>0;
    p(3,:)<-min_altitude;
              };
Tvariable pdesired [3,1];
Tvariable vdesired [3,1];
Tvariable lambda_v [];
Tvariable lambda_thrust [];
Jp2 = tsIntegral(sum((p-repmat(pdesired,[1,T])).^2,1),Ts);
Jv2 = tsIntegral(sum((v-repmat(vdesired,[1,T])).^2,1),Ts);
Jthrust = tsIntegral(m_thrust,Ts);
J = Jp2+lambda_v*Jv2+lambda_thrust*Jthrust;
outputExpressions = struct('J',J,'Jp2',Jp2,'Jv2',Jv2,'Jthrust',Jthrust,'u',u,...
                           'm_thrust',m_thrust,'p',p,'v',v,'a',a,...
                           'R_ib1',R_ib1,'R_ib2',R_ib2,'R_ib3',R_ib3,'positive2',positive2);

% verbose level 2: below it, the C solver does not compile with clang >= 13
classname = cmex2optimizeCS('classname','tmp_quadcopter',...
                            'objective',J,...
                            'optimizationVariables',{p,u,positive2},...
                            'constraints',[dynamics;constraints],...
                            'outputExpressions',outputExpressions,...
                            'parameters',{Ts;pinit;vinit;pdesired;vdesired;b_drag;...
                                          min_thrust;max_thrust;min_altitude;...
                                          lambda_v;lambda_thrust},...
                            'addEye2Hessian',true,...
                            'adjustAddEye2Hessian',true,...
                            'scaleInequalities',true,...
                            'allowSave',false,...
                            'solverVerboseLevel',2);

obj = feval(classname);
mu0 = 1e-3;
maxIter = 1000;
saveIter = -1;

Ts = .02;
b_drag = .1;
min_altitude = -.1;
min_thrust = 5;
max_thrust = 20;
lambda_v = 0.05;
lambda_thrust = .05;
setP_Ts(obj,Ts);
setP_b_drag(obj,b_drag);
setP_min_altitude(obj,min_altitude);
setP_min_thrust(obj,min_thrust);
setP_max_thrust(obj,max_thrust);
setP_lambda_v(obj,lambda_v);
setP_lambda_thrust(obj,lambda_thrust);

pinit = [0;0;0];
vinit = [0;0;0];
pdesired = [0;10;-5]/2;
vdesired = [0;0;0];
setP_pdesired(obj,pdesired);
setP_vdesired(obj,vdesired);
g = [0;0;9.8];

history = struct('pinit',zeros(3,nSteps),'vinit',zeros(3,nSteps),'u',zeros(3,nSteps),...
                 'J',zeros(1,nSteps),'status',zeros(1,nSteps),'iter',zeros(1,nSteps),...
                 'time',zeros(1,nSteps));
for step = 1:nSteps
    setP_pinit(obj,pinit);
    setP_vinit(obj,vinit);
    pfinal = pinit+(pdesired-pinit)/10;
    t = (1:T)*Ts;
    cs = spline([t(1),t(2),t(3),t(end)],[pinit,pinit+Ts*vinit,pinit+2*Ts*vinit,pfinal]);
    pStart = ppval(cs,t);
    setV_p(obj,pStart);
    vStart = tsDerivative(pStart,Ts);
    aStart = tsDerivative2(pStart,Ts);
    setV_u(obj,aStart+b_drag.*vStart-g);
    setV_positive2(obj,ones(T,1));
    [status,iter,time] = solve(obj,mu0,int32(maxIter),int32(saveIter));
    out = getOutputs(obj);
    if step == 1
        u1 = full(out.u); p1 = full(out.p); J1 = out.J; iter1 = double(iter);
    end
    history.pinit(:,step) = pinit;
    history.vinit(:,step) = vinit;
    history.u(:,step) = out.u(:,1);
    history.J(step) = out.J;
    history.status(step) = double(status);
    history.iter(step) = double(iter);
    history.time(step) = time;
    gRu = g+out.R_ib3(:,1)*out.m_thrust(1);
    [~,yout] = ode23(@(t,pv)[pv(4:6,:);-b_drag*pv(4:6,:)+gRu],[0,Ts],[pinit;vinit]);
    pinit = yout(end,1:3)';
    vinit = yout(end,4:6)';
    fprintf('step %4d: status %d, %3d iterations, J = %.10g\n',step,status,iter,out.J);
end
save(fullfile(folder,'mpc_quadcopter_tenscalc.mat'),'history','u1','p1','J1','iter1','nSteps');
end
