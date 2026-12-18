function mpc_dcmotor_tenscalc(folder, nSteps)
% Reference results of TensCalc's examples/mpcmhe/mpc_dcmotor.m, for examples/mpc_dcmotor.py.
%
% The MATLAB example without its prompt and its plots: the same solver (cmex2optimizeCS, T = 30,
% forward-Euler dynamics, bounds on the future states and on the controls), the same data and cold
% start (seed 0), and nSteps steps of the MPC loop (150 in the example). With TensCalc,
% FunParTools and CmexTools on MATLAB's path:
%
%    matlab -sd <folder> -batch "addpath('<repo>/benchmarks'); mpc_dcmotor_tenscalc('.', 150)"
%
% The generated solver goes to the current folder. The history goes to
% folder/mpc_dcmotor_tenscalc.mat: for each step, the initial state xinit, the applied control u,
% the cost J, the status and the number of iterations; and the outputs of the first solve (u1, x1,
% J1, iter1).

if nargin < 2
    nSteps = 150;
end
T = 30;
nX = 2;
nU = 1;

Tcalculus.clear();
Tvariable Ts [];
Tvariable x [nX,T];
Tvariable u [nU,T-1];
Tvariable xinit [nX,1];
Tvariable p [];
Tvariable k [];
A = [0,1;0,p];
B = [0;k];
dynamics = {
    x(:,2:end)==x(:,1:end-1)+Ts*(A*x(:,1:end-1)+B*u);
    x(:,1)==xinit;
           };
Tvariable min_x [nX,1];
Tvariable max_x [nX,1];
Tvariable min_u [nU,1];
Tvariable max_u [nU,1];
constraints = {
    x(:,2:end)>=repmat(min_x,[1,T-1]);
    x(:,2:end)<=repmat(max_x,[1,T-1]);
    u>=repmat(min_u,[1,T-1]);
    u<=repmat(max_u,[1,T-1]);
              };
Tvariable ref [1,T];
Tvariable lambda_u [];
Jx2 = tsIntegral(sum((x(1,:)-ref).^2,1),Ts);
Ju2 = tsIntegral(sum(u.^2,1),Ts);
J = Jx2+lambda_u*Ju2;
uWarm = [u(:,2:end),zeros(nU,1)];
xWarm = [x(:,[2:end,end])];
xWarm = max(xWarm,repmat(min_x+.05*(max_x-min_x),[1,T]));
xWarm = min(xWarm,repmat(max_x-.05*(max_x-min_x),[1,T]));
uWarm = max(uWarm,repmat(min_u+.05*(max_u-min_u),[1,T-1]));
uWarm = min(uWarm,repmat(max_u-.05*(max_u-min_u),[1,T-1]));
outputExpressions = struct('J',J,'Jx2',Jx2,'Ju2',Ju2,'u',u,'x',x,'ref',ref,...
                           'xWarm',xWarm,'uWarm',uWarm);

% verbose level 2: below it, the C solver does not compile with clang >= 13
classname = cmex2optimizeCS('classname','tmp_mpc_dcmotor',...
                            'objective',J,...
                            'optimizationVariables',{u,x},...
                            'constraints',[dynamics;constraints],...
                            'outputExpressions',outputExpressions,...
                            'parameters',{Ts;p;k;xinit;ref;min_x;max_x;min_u;max_u;lambda_u},...
                            'addEye2Hessian',true,...
                            'adjustAddEye2Hessian',true,...
                            'scaleInequalities',true,...
                            'allowSave',false,...
                            'solverVerboseLevel',2);

obj = feval(classname);
mu0 = 1e-3;
maxIter = 100;
saveIter = -1;

s = RandStream('mt19937ar','Seed',0);
RandStream.setGlobalStream(s);

refFun = @(t)-.35*sign(sin(.5*t));
Ts = .1;
p = -2;
k = 1;
A = [0,1;0,p];
B = [0;k];
min_x = [-.4;-.3];
max_x = [.4;.3];
min_u = -1;
max_u = 1;
lambda_u = 1/50;
setP_Ts(obj,Ts);
setP_p(obj,p);
setP_k(obj,k);
setP_min_x(obj,min_x);
setP_max_x(obj,max_x);
setP_min_u(obj,min_u);
setP_max_u(obj,max_u);
setP_lambda_u(obj,lambda_u);

xinit = [.2;.2];
xWarm = xinit+.01*rand(nX,T);
uWarm = .01*rand(nU,T-1);

t = 0;
history = struct('xinit',zeros(nX,nSteps),'u',zeros(nU,nSteps),'J',zeros(1,nSteps),...
                 'status',zeros(1,nSteps),'iter',zeros(1,nSteps),'time',zeros(1,nSteps));
for step = 1:nSteps
    setP_ref(obj,refFun(t+(0:T-1)*Ts));
    setP_xinit(obj,xinit);
    setV_u(obj,uWarm);
    setV_x(obj,xWarm);
    [status,iter,time] = solve(obj,mu0,int32(maxIter),int32(saveIter));
    out = getOutputs(obj);
    if step == 1
        u1 = full(out.u); x1 = full(out.x); J1 = out.J; iter1 = double(iter);
    end
    history.xinit(:,step) = xinit;
    history.u(:,step) = out.u(:,1);
    history.J(step) = out.J;
    history.status(step) = double(status);
    history.iter(step) = double(iter);
    history.time(step) = time;
    [~,yout] = ode23(@(t,x)A*x+B*out.u(:,1),[0,Ts],xinit);
    xinit = yout(end,:)';
    t = t+Ts;
    xWarm = full(out.xWarm);
    uWarm = full(out.uWarm);
    fprintf('step %4d: status %d, %3d iterations, J = %.8g, u(1) = %.8g\n',...
            step,status,iter,out.J,out.u(1));
end
save(fullfile(folder,'mpc_dcmotor_tenscalc.mat'),'history','u1','x1','J1','iter1','nSteps');
end
