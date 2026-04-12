#!/usr/bin/env python3
from __future__ import annotations

import ast
import base64
import lzma
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "records/track_10min_16mb/2026-04-08_PR1413_SP8192_QK5_LegalTTT_1.0842/train_gpt.py"
TARGET = ROOT / "records/track_non_record_16mb/2026-04-12_SP8192_ParResid_LegalHedgeTTT/train_gpt.py"


def decode_packed_source(path: Path) -> str:
    src = path.read_text(encoding="utf-8")
    if not src.startswith("import lzma as L,base64 as B"):
        return src
    mod = ast.parse(src)
    expr = mod.body[1].value.args[0]
    payload = base64.b85decode(ast.literal_eval(expr.args[0].args[0]))
    kwargs = {
        kw.arg: eval(compile(ast.Expression(kw.value), "<ast>", "eval"), {"L": lzma})  # noqa: S307
        for kw in expr.keywords
    }
    return lzma.decompress(payload, **kwargs).decode()


def pack_source(code: str) -> str:
    payload = lzma.compress(code.encode("utf-8"), preset=9 | lzma.PRESET_EXTREME)
    encoded = base64.b85encode(payload).decode("ascii")
    return 'import lzma as L,base64 as B\nexec(L.decompress(B.b85decode("""' + encoded + '""")))\n'


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"expected exactly one match, found {count} for snippet starting {old[:80]!r}")
    return text.replace(old, new, 1)


def replace_exact_count(text: str, old: str, new: str, expected: int) -> str:
    count = text.count(old)
    if count != expected:
        raise RuntimeError(f"expected exactly {expected} matches, found {count} for snippet starting {old[:80]!r}")
    return text.replace(old, new)


def replace_between(text: str, start_marker: str, end_marker: str, replacement: str) -> str:
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    return text[:start] + replacement + text[end:]


BLOCK_REPLACEMENT = textwrap.dedent(
    """
    class Block(nn.Module):
        def __init__(self,dim,num_heads,num_kv_heads,mlp_mult,rope_base,qk_gain_init,train_seq_len,layer_idx=0,ln_scale=False):
            super().__init__()
            self.attn_norm=RMSNorm()
            self.mlp_norm=RMSNorm()
            self.attn=CausalSelfAttention(dim,num_heads,num_kv_heads,rope_base,qk_gain_init,train_seq_len)
            self.mlp=MLP(dim,mlp_mult)
            self.attn_scale=nn.Parameter(torch.ones(dim,dtype=torch.float32))
            self.mlp_scale=nn.Parameter(torch.ones(dim,dtype=torch.float32))
            self.resid_mix=nn.Parameter(torch.stack((torch.ones(dim),torch.zeros(dim))).float())
            self.ln_scale_factor=1./math.sqrt(layer_idx+1)if ln_scale else 1.
            self.parallel=False
        def forward(self,x,x0):
            mix=self.resid_mix.to(dtype=x.dtype)
            x_in=mix[0][None,None,:]*x+mix[1][None,None,:]*x0
            attn_out=self.attn(self.attn_norm(x_in)*self.ln_scale_factor)
            if self.parallel:
                mlp_out=self.mlp(self.mlp_norm(x_in)*self.ln_scale_factor)
                x_out=x_in+self.attn_scale.to(dtype=x_in.dtype)[None,None,:]*attn_out+self.mlp_scale.to(dtype=x_in.dtype)[None,None,:]*mlp_out
            else:
                x_out=x_in+self.attn_scale.to(dtype=x_in.dtype)[None,None,:]*attn_out
                x_out=x_out+self.mlp_scale.to(dtype=x_out.dtype)[None,None,:]*self.mlp(self.mlp_norm(x_out)*self.ln_scale_factor)
            return x_out
    """
).lstrip()


EVAL_REPLACEMENT = textwrap.dedent(
    """
    class PackedStreamingNgramCache:
        def __init__(self,vocab_size,max_n=5):
            self.vocab_size=vocab_size
            self.max_n=max_n
            self.token_bits=max(1,int(vocab_size-1).bit_length())
            self.use_bitpack=(1<<self.token_bits)==vocab_size
            self.totals=[{}for _ in range(max_n+1)]
            self.counts=[{}for _ in range(max_n+1)]
            self.history=[]
        def _append(self,code,token):
            return(code<<self.token_bits)|int(token)if self.use_bitpack else code*self.vocab_size+int(token)
        def _ctx_code(self,width):
            code=0
            for tok in self.history[-width:]:
                code=self._append(code,tok)
            return code
        def lookup(self,target,min_count=2):
            for n in range(min(self.max_n,len(self.history)+1),1,-1):
                ctx=self._ctx_code(n-1)
                total=self.totals[n].get(ctx,0)
                if total<min_count:
                    continue
                cnt=self.counts[n].get(self._append(ctx,target),0)
                if cnt>0:
                    return math.log(cnt/total),n,total
            return None
        def observe(self,token):
            for n in range(2,min(self.max_n,len(self.history)+1)+1):
                ctx=self._ctx_code(n-1)
                self.totals[n][ctx]=self.totals[n].get(ctx,0)+1
                joint=self._append(ctx,token)
                self.counts[n][joint]=self.counts[n].get(joint,0)+1
            self.history.append(int(token))
            if len(self.history)>self.max_n-1:
                del self.history[0]
    def confidence_to_log_threshold(confidence_threshold):
        if confidence_threshold<=0.:
            return float('-inf')
        if confidence_threshold>=1.:
            return 0.
        return math.log(confidence_threshold)
    def eval_val_sliding_ttt(h,base_model,rank,world_size,device,val_data,stride):
        seq_len=h.eval_seq_len
        total_tokens=val_data.val_tokens.numel()-1
        ttt_chunk=h.ttt_chunk_tokens
        context_size=seq_len-stride
        window_starts=[ws for ws in range(0,total_tokens,stride)if ws+context_size<total_tokens]
        num_chunks=(total_tokens+ttt_chunk-1)//ttt_chunk
        chunk_windows=[[]for _ in range(num_chunks)]
        for ws in window_starts:
            end=min(ws+seq_len,total_tokens)
            wlen=end-ws
            s=0 if ws==0 else context_size
            scored_start=ws+s
            ci=min(scored_start//ttt_chunk,num_chunks-1)
            chunk_windows[ci].append(ws)
        log(f"ttt_sliding:start chunks={num_chunks} chunk_tokens={ttt_chunk} total_windows={len(window_starts)} stride={stride} ttt_lr={h.ttt_lr} ttt_epochs={h.ttt_epochs} freeze_blocks={h.ttt_freeze_blocks} parallel_start={h.parallel_residual_start} ngram_ttt={int(h.ngram_ttt_enabled)}")
        compiled_logits=torch.compile(base_model.forward_logits,dynamic=False,fullgraph=True)
        loss_sum=torch.zeros((),device=device,dtype=torch.float64)
        token_count=torch.zeros((),device=device,dtype=torch.float64)
        byte_count=torch.zeros((),device=device,dtype=torch.float64)
        frozen_block_ids=set(range(min(h.ttt_freeze_blocks,len(base_model.blocks))))
        ttt_params=[]
        ngram_cache=PackedStreamingNgramCache(h.vocab_size,h.ngram_max_n)if h.ngram_ttt_enabled else None
        log_conf_thresh=confidence_to_log_threshold(h.ngram_confidence_threshold)
        hedge_log_weights=np.array([h.ngram_neural_bias,0.0],dtype=np.float64)if h.ngram_hedge_enabled else None
        for(name,p)in base_model.named_parameters():
            freeze=False
            for bi in frozen_block_ids:
                if f"blocks.{bi}."in name:
                    freeze=True
                    break
            if freeze:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
                ttt_params.append(p)
        log(f"ttt_sliding:params unfrozen={sum(p.numel()for p in ttt_params)} frozen={sum(p.numel()for p in base_model.parameters()if not p.requires_grad)}")
        optimizer=torch.optim.SGD(ttt_params,lr=h.ttt_lr,momentum=h.ttt_momentum)
        t0=time.perf_counter()
        batch_seqs=h.ttt_batch_seqs
        for ci in range(num_chunks):
            windows=chunk_windows[ci]
            if not windows:
                continue
            chunk_start=ci*ttt_chunk
            chunk_end=min((ci+1)*ttt_chunk,total_tokens)
            my_s=len(windows)*rank//world_size
            my_e=len(windows)*(rank+1)//world_size
            my_windows=windows[my_s:my_e]
            base_model.eval()
            with torch.no_grad():
                for bi in range(0,len(my_windows),batch_seqs):
                    batch_ws=my_windows[bi:bi+batch_seqs]
                    bsz=len(batch_ws)
                    x_batch=torch.zeros(bsz,seq_len,dtype=torch.int64,device=device)
                    y_batch=torch.zeros(bsz,seq_len,dtype=torch.int64,device=device)
                    wlens=[]
                    for(i,ws)in enumerate(batch_ws):
                        end=min(ws+seq_len,total_tokens)
                        wlen=end-ws
                        wlens.append(wlen)
                        chunk_tok=val_data.val_tokens[ws:end+1].to(dtype=torch.int64,device=device)
                        x_batch[i,:wlen]=chunk_tok[:-1]
                        y_batch[i,:wlen]=chunk_tok[1:]
                    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                        logits=compiled_logits(x_batch)
                    logits_f=logits.float()
                    log_sm=F.log_softmax(logits_f,dim=-1)
                    nll=F.cross_entropy(logits_f.reshape(-1,logits_f.size(-1)),y_batch.reshape(-1),reduction='none').reshape(bsz,seq_len)
                    for(i,ws)in enumerate(batch_ws):
                        wlen=wlens[i]
                        s=0 if ws==0 else context_size
                        tgt=y_batch[i,s:wlen]
                        prev=x_batch[i,s:wlen]
                        scored_nll=nll[i,s:wlen].to(torch.float64).clone()
                        max_logp=log_sm[i,s:wlen].amax(dim=-1).tolist()
                        model_lps=log_sm[i,s:wlen].gather(1,tgt[:,None]).squeeze(1).tolist()
                        for j,target in enumerate(tgt.tolist()):
                            if ngram_cache is not None and max_logp[j]<=log_conf_thresh:
                                lookup=ngram_cache.lookup(target,h.ngram_min_count)
                                if lookup is not None:
                                    ng_lp,_,_=lookup
                                    model_lp=float(model_lps[j])
                                    if hedge_log_weights is not None:
                                        norm=np.logaddexp.reduce(hedge_log_weights)
                                        mix_lp=np.logaddexp(hedge_log_weights[0]-norm+model_lp,hedge_log_weights[1]-norm+ng_lp)
                                        scored_nll[j]=-mix_lp
                                        hedge_log_weights[0]-=h.ngram_hedge_eta*(-model_lp)
                                        hedge_log_weights[1]-=h.ngram_hedge_eta*(-ng_lp)
                                    else:
                                        lam=h.ngram_lambda
                                        a=math.log(max(1.-lam,1e-9))+model_lp
                                        b=math.log(max(lam,1e-9))+ng_lp
                                        scored_nll[j]=-(max(a,b)+math.log1p(math.exp(-abs(a-b))))
                            if ngram_cache is not None:
                                ngram_cache.observe(target)
                        loss_sum+=scored_nll.sum()
                        token_count+=float(wlen-s)
                        tb=val_data.base_bytes_lut[tgt].to(torch.float64)
                        tb+=(val_data.has_leading_space_lut[tgt]&~val_data.is_boundary_token_lut[prev]).to(torch.float64)
                        byte_count+=tb.sum()
            is_last_chunk=ci==num_chunks-1
            if not is_last_chunk and h.ttt_epochs>0:
                base_model.train()
                chunk_seqs=(chunk_end-chunk_start)//seq_len
                if chunk_seqs>0:
                    cos_lr=h.ttt_lr*.5*(1.+math.cos(math.pi*ci/max(num_chunks-1,1)))
                    for pg in optimizer.param_groups:
                        pg['lr']=cos_lr
                    my_seq_s=chunk_seqs*rank//world_size
                    my_seq_e=chunk_seqs*(rank+1)//world_size
                    my_chunk_seqs=my_seq_e-my_seq_s
                    for _ep in range(h.ttt_epochs):
                        for bs in range(0,my_chunk_seqs,batch_seqs):
                            be=min(bs+batch_seqs,my_chunk_seqs)
                            actual_bs=my_seq_s+bs
                            start_tok=chunk_start+actual_bs*seq_len
                            end_tok=chunk_start+(my_seq_s+be)*seq_len+1
                            if end_tok>val_data.val_tokens.numel():
                                continue
                            local=val_data.val_tokens[start_tok:end_tok].to(device=device,dtype=torch.int64)
                            x=local[:-1].reshape(-1,seq_len)
                            y=local[1:].reshape(-1,seq_len)
                            optimizer.zero_grad(set_to_none=True)
                            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                                loss=base_model(x,y)
                            loss.backward()
                            if world_size>1:
                                for p in ttt_params:
                                    if p.grad is not None:
                                        dist.all_reduce(p.grad,op=dist.ReduceOp.AVG)
                            torch.nn.utils.clip_grad_norm_(ttt_params,h.ttt_grad_clip)
                            optimizer.step()
            if rank==0 and(ci%10==0 or ci==num_chunks-1):
                elapsed=time.perf_counter()-t0
                rl=loss_sum.item()/max(token_count.item(),1)
                rbpb=rl/math.log(2.)*(token_count.item()/max(byte_count.item(),1))
                log(f"  ttt_chunk [{ci+1}/{num_chunks}] bpb={rbpb:.6f} time={elapsed:.1f}s")
        if dist.is_available()and dist.is_initialized():
            dist.all_reduce(loss_sum,op=dist.ReduceOp.SUM)
            dist.all_reduce(token_count,op=dist.ReduceOp.SUM)
            dist.all_reduce(byte_count,op=dist.ReduceOp.SUM)
        val_loss=(loss_sum/token_count).item()
        val_bpb=val_loss/math.log(2.)*(token_count.item()/byte_count.item())
        if rank==0 and hedge_log_weights is not None:
            hw=hedge_log_weights-np.logaddexp.reduce(hedge_log_weights)
            log(f"ttt_sliding:hedge_final neural={math.exp(hw[0]):.6f} ngram={math.exp(hw[1]):.6f}")
        for p in base_model.parameters():
            p.requires_grad_(True)
        base_model.eval()
        log(f"ttt_sliding:done val_loss={val_loss:.6f}{ val_bpb=:.6f} elapsed={time.perf_counter()-t0:.1f}s")
        return val_loss,val_bpb
    """
).lstrip()


def transform(code: str) -> str:
    code = replace_exact_count(code, "with torch.inference_mode():", "with torch.no_grad():", 2)
    code = replace_once(
        code,
        "enable_looping_at=float(os.environ.get('ENABLE_LOOPING_AT',.5));min_lr=float(os.environ.get('MIN_LR',.0));",
        "enable_looping_at=float(os.environ.get('ENABLE_LOOPING_AT',.5));parallel_residual_start=int(os.environ.get('PARALLEL_RESIDUAL_START',7));min_lr=float(os.environ.get('MIN_LR',.0));",
    )
    code = replace_once(
        code,
        "ttt_grad_clip=float(os.environ.get('TTT_GRAD_CLIP',1.));compressor=os.environ.get('COMPRESSOR','brotli');",
        "ttt_grad_clip=float(os.environ.get('TTT_GRAD_CLIP',1.));ngram_ttt_enabled=bool(int(os.environ.get('NGRAM_TTT_ENABLED','0')));ngram_max_n=int(os.environ.get('NGRAM_MAX_N',5));ngram_lambda=float(os.environ.get('NGRAM_LAMBDA',.20));ngram_min_count=int(os.environ.get('NGRAM_MIN_COUNT',2));ngram_confidence_threshold=float(os.environ.get('NGRAM_CONFIDENCE_THRESHOLD',.35));ngram_hedge_enabled=bool(int(os.environ.get('NGRAM_HEDGE_ENABLED','0')));ngram_hedge_eta=float(os.environ.get('NGRAM_HEDGE_ETA',.08));ngram_neural_bias=float(os.environ.get('NGRAM_NEURAL_BIAS',1.25));compressor=os.environ.get('COMPRESSOR','brotli');",
    )
    code = replace_between(code, "class Block(nn.Module):\n", "class GPT(nn.Module):\n", BLOCK_REPLACEMENT)
    code = replace_once(
        code,
        "\t\tif h.xsa_last_n>0:\n\t\t\tfor i in range(max(0,h.num_layers-h.xsa_last_n),h.num_layers):self.blocks[i].attn.use_xsa=True\n\t\tself.looping_active=False\n",
        "\t\tif h.xsa_last_n>0:\n\t\t\tfor i in range(max(0,h.num_layers-h.xsa_last_n),h.num_layers):self.blocks[i].attn.use_xsa=True\n\t\tif h.parallel_residual_start>=0:\n\t\t\tfor i in range(h.parallel_residual_start,h.num_layers):self.blocks[i].parallel=True\n\t\tself.looping_active=False\n",
    )
    code = replace_between(code, "def eval_val_sliding_ttt(", "def timed_eval(", EVAL_REPLACEMENT)
    code = replace_once(
        code,
        "\t\tif h.num_loops>0:ttt_model.looping_active=True\n\t\ttimed_eval('legal_ttt_exact',eval_val_sliding_ttt,h,ttt_model,h.rank,h.world_size,device,val_data,stride=h.eval_stride);del ttt_model\n",
        "\t\tif h.num_loops>0:ttt_model.looping_active=True\n\t\tlabel='legal_ttt_ngram_exact' if h.ngram_ttt_enabled else 'legal_ttt_exact';timed_eval(label,eval_val_sliding_ttt,h,ttt_model,h.rank,h.world_size,device,val_data,stride=h.eval_stride);del ttt_model\n",
    )
    return code


def main() -> None:
    decoded = decode_packed_source(SOURCE)
    transformed = transform(decoded)
    compile(transformed, str(TARGET), "exec")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(pack_source(transformed), encoding="utf-8")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
