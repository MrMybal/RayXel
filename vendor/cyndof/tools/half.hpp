#pragma once
// Diagnostic only. Prefer the nearest of four surfaces for the low-resolution guide.
// Reconstruct with a depth- and CoC-weighted tent, falling back to sharp on missing support.
void compareHalf(){
    std::ofstream csv("results/half.csv", std::ios::binary);
    csv<<"scene,frame,focus,full_log_mae,half_log_mae,full_edge,half_edge\n";
    for(U scene:{4u,5u})for(U t:{1u,3u,5u}){
        auto a=miniature(scene,t,1,512);CpuSession session;
        if(!session.load("models/rt.cnd",Mode::Realtime))throw std::runtime_error("model");
        auto input=a.inputs(Mode::Realtime);input.frame.strict=true;input.frame.temporal=false;
        auto native=session.process(input);
        std::vector<Guide> small;std::vector<RGB> colors;
        for(int y=0;y<48;y+=2)for(int x=0;x<48;x+=2){
            int i=y*48+x;float z=INFINITY;
            for(int j:{0,1,48,49})z=std::min(z,a.guide[i+j].z);
            RGB sum{};float n=0;
            for(int j:{0,1,48,49})if(a.guide[i+j].z==z){sum=sum+a.sharp[i+j];n++;}
            small.push_back({z});colors.push_back(sum/n);
        }
        input.frame.width=input.frame.height=24;
        input.lens.cap*=.5f;input.guides=small;input.sharp=colors;
        auto low=session.process(input);
        double full=0,half=0,fullEdge=0,halfEdge=0;U edges=0;
        for(int y=8;y<40;++y)for(int x=8;x<40;++x){
            int i=y*48+x;
            float px=(x+.5f)*.5f-.5f,py=(y+.5f)*.5f-.5f;
            float z=a.guide[i].z,c=a.lens.coc(z,48);RGB sum{};float n=0;
            for(int v=int(py);v<=int(py)+1;++v)for(int u=int(px);u<=int(px)+1;++u){
                int j=v*24+u;
                float dc=std::abs(2*input.lens.coc(small[j].z,24)-c);
                float wt=(1-std::abs(u-px))*(1-std::abs(v-py))*sat(1-dc)*sat(1-10*std::abs(z-small[j].z)/z);
                sum=sum+low.hdr[j]*wt;n+=wt;
            }
            float err=norm(logColor(n>0?sum/n:a.sharp[i])-logColor(a.target[i]));
            float ref=norm(logColor(native.hdr[i])-logColor(a.target[i]));
            half+=err;full+=ref;
            if(a.guide[i-1].id!=a.guide[i+1].id){fullEdge+=ref;halfEdge+=err;edges++;}
        }
        csv<<scene<<","<<t<<","<<a.lens.focus<<","<<full/1024<<","<<half/1024<<","<<fullEdge/edges<<","<<halfEdge/edges<<"\n";
    }
}
