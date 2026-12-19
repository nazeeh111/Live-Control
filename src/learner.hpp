#pragma once
#include "net.hpp"
#include <numeric>

namespace live {
constexpr int LANES=4, T=32, B=LANES*T, EPOCHS=3, CAND=4;
constexpr double gamma_rl=.99, lambda=.95;
struct Agent {
    int task=0, ppo=0, batches=0;
    double lr=0, ent=0;
    Actor actor;
    Critic critic;
    std::array<Env,LANES> lanes{};
    std::array<Rng,LANES> policy_rng{};
    Rng perm;
    // Independent tails can be grafted at a batch boundary. Physical state,
    // unfinished episodes and all optimiser variables are preserved.
    void streams(U64 seed) {
        Rng keys{seed};
        for (int i=0;i<LANES;i++) {
            lanes[i].rng.state=keys.next();
            policy_rng[i].state=keys.next();
        }
        perm.state=keys.next();
    }
    void start(int t,int recipe,U64 seed,double rate,double entropy) {
        task=t; ppo=recipe; lr=rate; ent=entropy;
        Rng rng{mix(seed)};
        actor.net.init(rng); critic.net.init(rng);
        streams(rng.next());
        for(auto &env:lanes) env.reset(task);
    }
};
struct Item {
    Obs x{};
    Prob old{};
    double r=0, val=0, adv=0, target=0, boot=0;
    int action=0;
    bool end=false;
};
using Batch=std::array<Item,B>;
using Perms=std::array<std::array<int,B>,EPOCHS>;

// Supplemental telemetry is accumulated only for the requested information set.
struct Stats {
    double sum=0, ss=0, count=0, rewards=0;
    double entropy=0, kl=0, clipped=0, mse=0, ev=0, adv_sd=0;
    double grad=0, delta=0, vgrad=0, vdelta=0;
    double actor_steps=0, critic_steps=0, probe=0, boot=0, forward=0;
    double rejected=0, skipped=0;
};
inline void rollout(Agent &s,Batch &batch,Stats &m,int info) {
    auto &spec=specs[s.task];
    double av=0, a2=0, tv=0, t2=0;
    for (int i=0;i<LANES;i++) {
        auto &env=s.lanes[i];
        for(int j=0;j<T;j++) {
            Item &b=batch[i*T+j];
            b.x=env.observe(s.task);
            b.val=s.critic.net.value(b.x);
            b.old=s.actor.net.policy(s.actor.net.features(b.x),spec.actions);
            b.action=draw_action(b.old,spec.actions,s.policy_rng[i]);
            Outcome o=env.step(s.task,b.action);
            b.r=o.reward*spec.train_scale;
            env.ret+=o.reward;
            b.end=o.terminal || env.age>=spec.limit;
            if(info>=1) m.rewards+=o.reward;
            if (b.end) {
                if(info>=1) { m.sum+=env.ret; m.ss+=sq(env.ret); m.count++; }
                if(!o.terminal) {
                    b.boot=s.critic.net.value(env.observe(s.task)); m.boot++;
                }
                env.reset(s.task);
            }
        }
        if(!batch[(i+1)*T-1].end) {
            batch[(i+1)*T-1].boot=s.critic.net.value(env.observe(s.task)); m.boot++;
        }
        double gae=0;
        for(int j=T-1;j>=0;j--) {
            Item &b=batch[i*T+j];
            double v=(b.end || j==T-1)?b.boot:batch[i*T+j+1].val;
            gae=b.r+gamma_rl*v-b.val+(b.end?0.:gamma_rl*lambda*gae);
            b.adv=gae; b.target=b.val+gae;
            av+=gae; a2+=gae*gae;
            if(info>=2){ tv+=b.target; t2+=sq(b.target); }
        }
    }
    av/=B; double var=max(0.,a2/B-av*av);
    double scale=1/sqrt(var+1e-8);
    for (auto &b:batch) b.adv=(b.adv-av)*scale;
    if(info>=2) {
        m.adv_sd+=sqrt(var); m.mse+=a2/B;
        m.ev+=clamp(1.-var/(max(0.,t2/B-sq(tv/B))+1e-6),-5.,1.);
    }
}
inline Perms permutations(Agent &s) {
    Perms p{};
    for (int e=0;e<(s.ppo?EPOCHS:1);e++) {
        std::iota(p[e].begin(),p[e].end(),0);
        if(s.ppo) for(int i=B-1;i>0;i--) std::swap(p[e][i],p[e][s.perm.choice(i+1)]);
    }
    return p;
}
inline void update_value(Agent &s,const Batch &batch,const Perms &p,Stats &m) {
    int size=s.ppo?B/2:B;
    for(int e=0;e<(s.ppo?EPOCHS:1);e++) for(int lo=0;lo<B;lo+=size) {
        Net<1> g;
        auto &v=s.critic.net;
        for(int j=lo;j<lo+size;j++) {
            const auto &b=batch[p[e][j]];
            auto h=v.features(b.x);
            double d=b.target-v.output(h,0);
            v.accumulate(g,b.x,h,&d,1);
        }
        Norm r=s.critic.apply(g,size,s.ppo?.008:.025);
        m.vgrad+=r.grad; m.vdelta+=r.update; m.critic_steps++;
    }
}
inline double entropy(const Prob &p,int n) {
    double e=0;
    for(int k=0;k<n;k++) e-=p[k]*std::log(p[k]);
    return e;
}
inline void update_actor(Actor &actor,const Batch &batch,const Perms &p,int n,
                         bool ppo,double lr,double ent,Stats &m) {
    int size=ppo?B/2:B;
    for(int e=0;e<(ppo?EPOCHS:1);e++) for(int lo=0;lo<B;lo+=size) {
        Net<ACTIONS> g;
        for (int j=lo;j<lo+size;j++) {
            const auto &b=batch[p[e][j]];
            auto h=actor.net.features(b.x);
            Prob q=ppo?actor.net.policy(h,n):b.old;
            const int a=b.action;
            double ratio=q[a]/b.old[a];
            double u=ratio*b.adv;
            if(ppo && ((b.adv>0 && ratio>1.2) || (b.adv<0 && ratio<.8))) u=0;
            Prob d{};
            for(int k=0;k<n;k++) d[k]=u*((a==k)-q[k]);
            if (ent>0) {
                double hq=0;
                Prob logs{};
                for(int k=0;k<n;k++) { logs[k]=std::log(q[k]); hq-=q[k]*logs[k]; }
                for(int k=0;k<n;k++) d[k]-=ent*q[k]*(logs[k]+hq);
            }
            actor.net.accumulate(g,b.x,h,d.data(),n);
        }
        Norm r=actor.apply(g,size,lr);
        m.grad+=r.grad; m.delta+=r.update; m.actor_steps++;
    }
}
// Off-policy candidate assessment. Split each rollout at terminal events
// and lane boundaries. Use log weights and a bootstrapped reward-to-go
// only on time/rollout truncation. Never query another simulator.
struct Estimate { double kl, wis, clipped, ess; };
inline Estimate assess(const Actor &actor,const Batch &batch,int n,bool wis) {
    double kl=0, clip=0, r=0, logw=0, disc=1, top=-1e300;
    std::array<double,B> returns{}, weights{};
    int z=0;
    for (int i=0;i<B;i++) {
        const auto &b=batch[i];
        auto p=actor.net.policy(actor.net.features(b.x),n);
        for(int a=0;a<n;a++) kl+=b.old[a]*std::log(b.old[a]/p[a]);
        double ratio=p[b.action]/b.old[b.action];
        clip+=abs(1-ratio)>.2;
        if(wis) {
            logw+=std::log(ratio);
            r+=disc*b.r; disc*=gamma_rl;
            if(b.end || (i+1)%T==0) {
                returns[z]=r+disc*b.boot;
                weights[z++]=logw; top=max(top,logw);
                r=logw=0; disc=1;
            }
        }
    }
    double v=0,w=0,w2=0;
    for(int j=0;j<z;j++) {
        double u=std::exp(weights[j]-top);
        v+=u*returns[j]; w+=u; w2+=u*u;
    }
    return {kl/B,wis?v/w:0.,clip/B,wis?w*w/w2:0.};
}

inline void batch_step(Agent &s,int action,int info,double bound,Stats &m,double *report) {
    Batch batch{};
    rollout(s,batch,m,info);
    Perms p=permutations(s);
    update_value(s,batch,p,m);
    const int n=specs[s.task].actions;
    if(bound>0) {
        // HOOF. Identical optimiser state and permutations for every candidate.
        // The critic update is independent of the candidate and shared.
        constexpr double factors[CAND]={.25,.65,1.25,2.5};
        double best=-1e300;
        int selected=-1;
        Actor chosen=s.actor;
        for(int j=0;j<CAND;j++) {
            Actor candidate=s.actor;
            update_actor(candidate,batch,p,n,s.ppo,s.lr*factors[j],s.ent,m);
            Estimate e=assess(candidate,batch,n,true); m.probe+=B;
            report[3*j]=e.kl; report[3*j+1]=e.wis; report[3*j+2]=e.ess;
            if(e.kl>bound) {m.rejected++; continue;}
            if(e.wis>best) {best=e.wis; selected=j; chosen=candidate;}
        }
        report[CAND*3]=selected;
        if(selected<0) m.skipped++;
        s.actor=chosen;
    } else {
        double scale=action==1?.25:(action==2?2.:1.);
        update_actor(s.actor,batch,p,n,s.ppo,s.lr*scale,action==3?.1:s.ent,m);
    }
    if(info>=2) {
        for (auto &b:batch) m.entropy+=entropy(b.old,n)/(B*std::log(double(n)));
        Estimate e=assess(s.actor,batch,n,false);
        m.kl+=e.kl; m.clipped+=e.clipped; m.forward+=B;
    }
    s.batches++;
}
} // namespace live
