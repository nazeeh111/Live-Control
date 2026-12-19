#include "../src/learner.hpp"
#include <cassert>
#include <iostream>

using namespace live;
void near(double a, double b,double tol=1e-9) {
    if(abs(a-b)>tol || !std::isfinite(a)) {
        std::cerr<<a<<" vs "<<b<<std::endl;
        throw std::runtime_error("numerical test failed");
    }
}
int main() {
    // Independent limiting cases, using no test-family policy or trajectory scores.
    Env e{};
    e.step(Cart,1);
    near(e.x,0); near(e.z,0);
    near(e.y,.1951219512195122); near(e.w,-.2926829268292683);
    e={};
    auto ac=e.step(Acrobot,1);
    near(ac.reward,-1);
    near(e.x,0); near(e.y,0); near(e.z,0); near(e.w,0);
    double total=0, soft=0;
    Env::draw(total,soft,1); Env::draw(total,soft,1);
    near(total,12); near(soft,1);
    Env::draw(total,soft,10); near(total,12); near(soft,0);
    e={}; e.x=-1.2; e.y=-.03;
    e.step(Mountain,0); near(e.x,-1.2); near(e.y,0);
    e={}; e.step(Pendulum,2); near(e.y,.3); near(e.x,.015);
    e={}; e.x=1; e.y=2; e.z=0; e.rng.state=531;
    e.step(Traffic,1);
    assert(e.x>=1 && e.y>=2 && e.z==1);

    // Differentiate the log policy + entropy objective numerically.
    Rng rng{1901};
    Net<ACTIONS> actor{},g{};
    actor.init(rng);
    Obs x{.2,-.4,.9,1,-.2};
    Hidden h=actor.features(x);
    Prob p=actor.policy(h,3), d{};
    auto f=[&](){
        auto q=actor.policy(actor.features(x),3);
        return .7*std::log(q[1])+.03*entropy(q,3);
    };
    for(int k=0;k<3;k++) d[k]=.7*((k==1)-p[k])-.03*p[k]*(std::log(p[k])+entropy(p,3));
    actor.accumulate(g,x,h,d.data(),3);
    std::array<double,300> analytic{};
    int i=0;
    g.each([&](double v){analytic[i++]=v;});
    i=0;
    actor.each([&](double &v){
        double keep=v;
        v=keep+1e-5; double high=f();
        v=keep-1e-5; double low=f();
        v=keep;
        near((high-low)/2e-5,analytic[i++],1e-8);
    });
    Agent a{};
    a.start(Catch,1,1,.008,.01);
    Batch batch{};
    Stats stats;
    rollout(a,batch,stats,2);
    near(stats.count,16); near(stats.boot,0);
    for(int i=0;i<B;i+=8){
        double expected=batch[i+7].r;
        near(batch[i+7].target,expected);
        for(int j=i+6;j>=i;j--){
            expected=batch[j].r+gamma_rl*((1-lambda)*batch[j+1].val+lambda*expected);
            near(batch[j].target,expected);
        }
    }
    auto base=assess(a.actor,batch,3,true);
    near(base.kl,0); near(base.ess,16); near(base.clipped,0);
    std::cout<<"dynamics, policy gradient, advantages and importance weights verified\n";
}
