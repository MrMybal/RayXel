# SPDX-License-Identifier: MIT
# Measure RayXel's 512x512 display PNGs or its flat RGBE exports. No tone conversion.
param(
    [Parameter(Mandatory)] [string] $Reference,
    [Parameter(Mandatory)] [string[]] $Images
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
if (-not ('CyNdlShowcase' -as [type])) {
    $references = @([System.Drawing.Bitmap].Assembly.Location, [System.Drawing.Color].Assembly.Location)
    if ($PSVersionTable.PSEdition -eq 'Core') {
        $references += @(Get-ChildItem "$PSHOME/System.*.dll" | Where-Object Name -Match 'Windows|Drawing|ComponentModel|Runtime' | ForEach-Object FullName)
    }
    Add-Type -ReferencedAssemblies ($references | Select-Object -Unique) -TypeDefinition @'
using System;
using System.IO;
using System.Drawing;
public static class CyNdlShowcase {
    static double[] Load(string f) {
        const int n=512*512;
        double[] a = new double[n*3];
        if (f.EndsWith(".hdr",StringComparison.OrdinalIgnoreCase)) {
            byte[] b=File.ReadAllBytes(f);
            const string header="#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 512 +X 512\n";
            if(b.Length!=header.Length+4*n) throw new Exception("Expected flat 512x512 RGBE");
            for(int j=0;j<header.Length;++j) if(b[j]!=header[j])throw new Exception("Invalid header");
            for(int i=0;i<n;++i) {
                int j=header.Length+4*i;
                double factor=b[j+3]==0?0:Math.Pow(2,b[j+3]-136);
                for(int c=0;c<3;c++) a[3*i+c]=b[j+c]*factor;
            }
        } else {
            using(Bitmap im=new Bitmap(f)){
                if(im.Width!=512 || im.Height!=512) throw new Exception("Expected 512x512 PNG");
                for(int i=0;i<n;++i){
                    Color p=im.GetPixel(i%512,i/512);
                    a[3*i]=p.R; a[3*i+1]=p.G; a[3*i+2]=p.B;
                }
            }
        }
        return a;
    }
    public static double[] Errors(string reference,string image){
        double[] a=Load(reference),b=Load(image), errors=new double[6], count=new double[5];
        for(int i=0;i<512*512;i++) {
            int x=i%512,y=i/512;
            double mae=0;
            for(int c=3*i;c<3*i+3;c++) {
                double d=a[c]-b[c];
                mae+=Math.Abs(d)/3;
                errors[5]+=d*d;
            }
            errors[0]+=mae; ++count[0];
            if(x>=318 && x<341 && y>=245 && y<260){errors[1]+=mae;++count[1];}
            if((x-344)*(x-344)+(y-294)*(y-294)<=53*53){errors[2]+=mae;++count[2];}
            if(x>=140 && x<259 && y>=210 && y<386){errors[3]+=mae;++count[3];}
            if((x-162)*(x-162)+(y-445)*(y-445)<=46*46){errors[4]+=mae;++count[4];}
        }
        for(int j=0;j<5;j++) errors[j]=Math.Round(errors[j]/count[j],6);
        errors[5]=Math.Round(Math.Sqrt(errors[5]/a.Length),6);
        return errors;
    }
}
'@
}
$ref = (Resolve-Path -LiteralPath $Reference).Path
foreach ($image in $Images) {
    $file = Get-Item -LiteralPath $image
    if ($file.Extension -ne [System.IO.Path]::GetExtension($ref)) { throw 'Inconsistent image extensions' }
    $m = [CyNdlShowcase]::Errors($ref,$file.FullName)
    [pscustomobject]@{image=$file.Name;mae=$m[0];highlight=$m[1];glass=$m[2];metal=$m[3];wax=$m[4];rmse=$m[5]}
}
