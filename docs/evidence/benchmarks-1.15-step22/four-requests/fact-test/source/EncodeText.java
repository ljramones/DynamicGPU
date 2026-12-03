package org.dynamisengine.nn.inference.llama31metal;
import java.nio.file.*;
import java.util.*;
import java.io.*;
public class EncodeText {
    public static void main(String[] args) throws Exception {
        LlamaTokenizer tok=LlamaTokenizer.load(Path.of(args[0]));
        for(int i=1;i<args.length;i++) {
            var p=Path.of(args[i]);int[] ids=tok.encode(Files.readString(p), false, false);
            try(var w=new PrintWriter(Files.newBufferedWriter(p.resolveSibling(p.getFileName()+".ids")))) {
                for(int id:ids) w.println(id);
            }
        }
    }
}
