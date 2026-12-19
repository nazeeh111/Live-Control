#include "learner.hpp"
#include <cstring>
#include <type_traits>
#include <vector>

using namespace live;
namespace {
// Explicit little-endian numerical fields. No memory dumps, native padding,
// functions, paths, object deserialisation or external dependencies.
struct Codec {
    unsigned char *data;
    int size, pos=0;
    bool read;
    template<class X> void operator()(X &x) {
        static_assert(sizeof(X)==4 || sizeof(X)==8);
        if (data) {
            if(pos+int(sizeof(X))>size) throw std::invalid_argument("short buffer");
            using Bits=std::conditional_t<sizeof(X)==4,std::uint32_t,U64>;
            Bits u=0;
            if(!read) std::memcpy(&u,&x,sizeof(X));
            for (size_t i=0;i<sizeof(X);i++) {
                if (read) u|=Bits(data[pos+i])<<(8*i);
                else data[pos+i]=static_cast<unsigned char>(u>>(8*i));
            }
            if (read) std::memcpy(&x,&u,sizeof(X));
        }
        pos+=sizeof(X);
    }
    template<int N> void learner(Optim<N> &opt) {
        auto f=[&](double &a){(*this)(a);};
        opt.net.each(f); opt.m.each(f); opt.v.each(f); f(opt.p1); f(opt.p2);
    }
    int code(Agent &s){
        auto &f=*this;
        std::uint32_t tag=0x4c430001;
        f(tag);
        if (tag!=0x4c430001) throw std::invalid_argument("bad format");
        f(s.task); f(s.ppo); f(s.batches); f(s.lr); f(s.ent);
        learner(s.actor); learner(s.critic);
        for (auto &e:s.lanes) {
            f(e.rng.state); f(e.age); f(e.x); f(e.y); f(e.z); f(e.w); f(e.k); f(e.ret);
        }
        for (auto &r:s.policy_rng) f(r.state);
        f(s.perm.state);
        if (data && (pos!=size || s.task<0 || s.task>=Tasks || s.ppo<0 || s.ppo>1))
            throw std::invalid_argument("bad state");
        return pos;
    }
};
}
extern "C" {
int state_size() {
    Agent a;
    return Codec{nullptr,0,0,false}.code(a);
}
int task_info(int t, double *info) {
    if (t<0 || t>=Tasks) return 0;
    auto s=specs[t];
    info[0]=s.lo; info[1]=s.hi; info[2]=s.limit; info[3]=s.actions; info[4]=s.train_scale;
    return 1;
}
const char* task_name(int t){ return t>=0 && t<Tasks?specs[t].name:nullptr; }
int init_agent(unsigned char *state,int size,int t,int recipe,U64 seed,double rate,double entropy){
    if (t<0 || t>=Tasks || recipe<0 || recipe>1 || !(rate>0 && rate<1)
        || !(entropy>=0 && entropy<1)) return 0;
    Agent a;
    a.start(t,recipe,seed,rate,entropy);
    try {return Codec{state,size,0,false}.code(a);}
    catch(...) {return 0;}
}
int train(unsigned char *state,int size,int action,int info,int batches,double bound,
          int fork_rng,U64 tail,double *out,double *probes){
    if(action<0 || action>4 || batches<=0 || info<0 || info>2 || bound<0
       || (bound>0 && (action!=0 || probes==nullptr))) return 0;
    try {
        Agent s;
        Codec{state,size,0,true}.code(s);
        if(fork_rng) s.streams(tail);
        if(action==4) s.actor.restart();
        Stats m{};
        for(int i=0;i<batches;i++)
            batch_step(s,action,info,bound,m,bound>0?probes+i*(3*CAND+1):nullptr);
        const double values[]={
            m.sum,m.ss,m.count,m.rewards,m.entropy/batches,m.kl/batches,m.clipped/batches,
            m.mse/batches,m.ev/batches,m.adv_sd/batches,m.grad/m.actor_steps,m.delta/m.actor_steps,
            m.vgrad/m.critic_steps,m.vdelta/m.critic_steps,
            m.actor_steps,m.critic_steps,m.probe,m.boot,m.forward,m.rejected,m.skipped
        };
        for(double d:values) if(!std::isfinite(d)) return 0;
        std::copy(std::begin(values),std::end(values),out);
        return Codec{state,size,0,false}.code(s);
    } catch(...) {return 0;}
}
int evaluate(unsigned char *state,int size,U64 seed,int episodes,double *returns,int *steps) {
    try {
        Agent s;
        Codec{state,size,0,true}.code(s);
        auto &spec=specs[s.task];
        Rng keys{seed};
        for (int i=0;i<episodes;i++) {
            Env env;
            env.rng.state=keys.next();
            Rng sampler{keys.next()};
            env.reset(s.task);
            while(env.age<spec.limit) {
                auto &net=s.actor.net;
                auto p=net.policy(net.features(env.observe(s.task)),spec.actions);
                auto o=env.step(s.task,draw_action(p,spec.actions,sampler));
                env.ret+=o.reward;
                if(o.terminal) break;
            }
            if(!std::isfinite(env.ret)) return 0;
            returns[i]=env.ret; steps[i]=env.age;
        }
        return 1;
    } catch(...) {return 0;}
}
}
