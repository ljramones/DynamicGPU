#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
namespace fs = std::filesystem;
constexpr int V=128256;
vector<float> load(const fs::path& path) {
    if (fs::file_size(path)!=4*V) throw runtime_error("incomplete logits "+path.string());
    vector<float> result(V);ifstream file(path,ios::binary);
    file.read(reinterpret_cast<char*>(result.data()),4*V);
    if(!file)throw runtime_error("read failed "+path.string());
    return result;
}
array<int,10> top(const vector<float>& a) {
    vector<int> ids(V);iota(ids.begin(),ids.end(),0);
    partial_sort(ids.begin(),ids.begin()+10,ids.end(),[&](int x,int y){return a[x]>a[y]||(a[x]==a[y] && x<y);});
    array<int,10> r;copy_n(ids.begin(),10,r.begin());return r;
}
int rank1(const vector<float>& a,int x) {
    int rank=1;for(int i=0;i<V;i++)rank+=(a[i]>a[x] || (a[i]==a[x] && i<x));return rank;
}
int main(int argc,char** argv) {
    if(argc!=7)return 2;
    fs::path base=argv[1];int start=stoi(argv[2]),last=stoi(argv[3]);string ref=argv[4],candidate=argv[5];ofstream out(argv[6]);out.exceptions(ios::badbit|ios::failbit);
    out<<setprecision(17)<<"position,arm,finite,max_abs,rms,kl_nats,native_top1,candidate_top1,native_top1_candidate_rank,candidate_top1_native_rank,native_margin,top10_overlap,verdict\n";
    for(int p=start;p<=last;p++) {
        string name="logits-"+to_string(p)+".f32";
        auto a=load(base/ref/name),b=load(base/candidate/name);
        bool finite=all_of(a.begin(),a.end(),[](float x){return isfinite(x);})&&all_of(b.begin(),b.end(),[](float x){return isfinite(x);});
        if(!finite){out<<p<<','<<candidate<<",0,,,,,,,,,,FAIL\n";continue;}
        auto ta=top(a),tb=top(b);
        double rms=0,mx=0,pa=0,pb=0,term=0;
        for(int i=0;i<V;i++){
            double d=double(a[i])-b[i],x=double(a[i])-a[ta[0]],y=double(b[i])-b[tb[0]],e=exp(x);
            rms+=d*d;mx=max(mx,abs(d));pa+=e;pb+=exp(y);term+=e*(x-y);
        }
        rms=sqrt(rms/V);double kl=term/pa+log(pb/pa);
        if(kl < -1e-9) throw runtime_error("negative KL");
        kl=max(0.0,kl);
        int ra=rank1(b,ta[0]),rb=rank1(a,tb[0]);
        int overlap=count_if(ta.begin(),ta.end(),[&](int x){return find(tb.begin(),tb.end(),x)!=tb.end();});
        bool pass=rms<=.15 && mx<=1.0 && kl<=.01 && ra<=5 && rb<=5;
        out<<p<<','<<candidate<<",1,"<<mx<<','<<rms<<','<<kl<<','<<ta[0]<<','<<tb[0]<<','<<ra<<','<<rb<<','<<double(a[ta[0]])-a[ta[1]]<<','<<overlap<<','<<(pass?"PASS":"FAIL")<<'\n';
    }
}
