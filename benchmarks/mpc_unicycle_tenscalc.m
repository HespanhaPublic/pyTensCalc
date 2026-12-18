function mpc_unicycle_tenscalc(folder, nSteps)
% Reference results of TensCalc's examples/mpcmhe/mpc_unicycle.m, for examples/mpc_unicycle.py.
%
% The MATLAB example without its prompt and its plots: the same solver (cmex2optimizeCS, T = 200,
% trapezoidal dynamics, |u| <= max_u), the same data and cold start (seed 0), and nSteps steps of
% the MPC loop (1000 in the example). With TensCalc, FunParTools and CmexTools on MATLAB's path:
%
%    matlab -sd <folder> -batch "addpath('<repo>/benchmarks'); mpc_unicycle_tenscalc('.', 100)"
%
% The generated solver goes to the current folder. The history goes to
% folder/mpc_unicycle_tenscalc.mat: for each step, the initial state xinit, the applied control u,
% the cost J, the status and the number of iterations; and the outputs of the first solve (u1, x1,
% J1, iter1).

if nargin < 2
    nSteps = 100;
end
T = 200;
nX = 5;
nU = 1;
nD = 2;

Tcalculus.clear();
Tvariable Ts [];
Tvariable x [nX,T];
Tvariable u [nU,T-1];
Tvariable d [nD,1];
Tvariable xinit [nX,1];
Tvariable v [];
dynamics = {
    x(:,2:end)==x(:,1:end-1)+Ts*[v*(cos(x(3,1:end-1))+cos(x(3,2:end)))/2;
                                 v*(sin(x(3,1:end-1))+sin(x(3,2:end)))/2;
                                 u;
                                 repmat(d,[1,T-1])];
    x(:,1)==xinit;
           };
Tvariable max_u [];
constraints = {u >= -max_u;
               u <= +max_u};
J = tsIntegral(sum((x(1:2,:)-x(4:5,:)).^2,1),Ts);
uWarm = [u(:,2:end),zeros(nU,1)];
xWarm = [x(:,[2:end,end])];
uWarm = max(uWarm,-.9*max_u);
uWarm = min(uWarm,.9*max_u);
outputExpressions = struct('J',J,'u',u,'x',x,'xWarm',xWarm,'uWarm',uWarm);

% verbose level 2: below it, the C solver does not compile with clang >= 13
classname = cmex2optimizeCS('classname','tmp_unicycle_pursuit',...
                            'objective',J,...
                            'optimizationVariables',{u,x},...
                            'constraints',[dynamics;constraints],...
                            'outputExpressions',outputExpressions,...
                            'parameters',{Ts;v;d;xinit;max_u},...
                            'addEye2Hessian',true,...
                            'adjustAddEye2Hessian',true,...
                            'scaleInequalities',true,...
                            'useInertia',true,...
                            'allowSave',false,...
                            'solverVerboseLevel',2);

obj = feval(classname);
mu0 = 1e0;
maxIter = 300;
saveIter = -1;

s = RandStream('mt19937ar','Seed',0);
RandStream.setGlobalStream(s);

Ts = .01;
d = [1;0];
v = 2;
max_u = 2;
setP_Ts(obj,Ts);
setP_d(obj,d);
setP_v(obj,v);
setP_max_u(obj,max_u);

xinit = [-1;-1;0;0;0];
xWarm = xinit+.01*rand(nX,T);
uWarm = .01*rand(nU,T-1);

history = struct('xinit',zeros(nX,nSteps),'u',zeros(nU,nSteps),'J',zeros(1,nSteps),...
                 'status',zeros(1,nSteps),'iter',zeros(1,nSteps),'time',zeros(1,nSteps));
for k = 1:nSteps
    setP_xinit(obj,xinit);
    setV_u(obj,uWarm);
    setV_x(obj,xWarm);
    [status,iter,time] = solve(obj,mu0,int32(maxIter),int32(saveIter));
    out = getOutputs(obj);
    if k == 1
        u1 = full(out.u); x1 = full(out.x); J1 = out.J; iter1 = double(iter);
    end
    history.xinit(:,k) = xinit;
    history.u(:,k) = out.u(:,1);
    history.J(k) = out.J;
    history.status(k) = double(status);
    history.iter(k) = double(iter);
    history.time(k) = time;
    [~,yout] = ode23(@(t,x)[v*cos(x(3,:)); v*sin(x(3,:)); out.u(:,1); d],[0,Ts],xinit);
    xinit = yout(end,:)';
    xWarm = full(out.xWarm);
    uWarm = full(out.uWarm);
    fprintf('step %4d: status %d, %3d iterations, J = %.8g, u(1) = %.8g\n',...
            k,status,iter,out.J,out.u(1));
end
save(fullfile(folder,'mpc_unicycle_tenscalc.mat'),'history','u1','x1','J1','iter1','nSteps');
end
