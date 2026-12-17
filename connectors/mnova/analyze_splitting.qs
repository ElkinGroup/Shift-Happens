/* Analyze a disposable copy of a processed trace using Mnova 17's local NMR
 * multiplet analyzer. No source documents, preferences or prediction service. */
function shiftHappensSplitting(root) {
    function write(value) {
        var f=new File(root+'/result.json');
        if(!f.open(File.WriteOnly)) throw new Error('Cannot write multiplet receipt');
        var t=new TextStream(f);t.codec='UTF-8';t.write(JSON.stringify(value));f.close();
    }
    var result={schema_version:1,started:true,mnova_version:Application.version.full},doc=null;
    var docs=Application.mainWindow.documents();
    for(var d=0;d<docs.length;d++) if(docs[d].pageItems.length) {
        result.error='Fresh Mnova process required; existing documents left untouched';write(result);return;
    }
    try {
        var f=new File(root+'/request.json');
        if(!f.open(File.ReadOnly)) throw new Error('Cannot read multiplet request');
        var t=new TextStream(f);t.codec='UTF-8';var r=JSON.parse(t.readAll());f.close();
        result.request_id=r.request_id;result.input_hash=r.input_hash;write(result);
        if(r.schema_version!==1 || r.method!=='mnova-observed-splitting-v1') throw new Error('Unsupported request');
        doc=new Document();Application.lockDocument(doc);
        // Mnova's endpoint is exclusive: extend it by exactly one sample.
        var s=new NMRSpectrum({1:{nucleus:'1H',frequency:r.frequency_mhz,from_ppm:r.x[0],
            to_ppm:r.x[r.x.length-1]+(r.x[1]-r.x[0]),size:r.x.length},title:'Shift Happens experimental splitting'});
        doc.newPage().addItem(s);s.solvent=r.solvent;
        nmr.beginModification(s);
        if(!s.setReal('all',r.y)) throw new Error('Cannot stage acquired intensities');
        nmr.endModification(s);
        result.staged_data=s.real('all');
        var p=new NMRProcessing(s.proc);p.setApplyNothing();
        var settings={'PP.Apply':true,'PP.Method':'Standard','PP.NoiseFactor':6,'PP.PeakType':'Positive',
            'PP.Parabolic':true,'Mult.Apply':true,'Mult.MinArea':0.05,'Mult.calcMethod':'Sum'};
        result.settings={};
        for(var key in settings){p.setParameter(key,settings[key]);result.settings[key]=p.getParameter(key);}
        if(!s.process(p)) throw new Error('Mnova multiplet analysis failed; check the NMR license');
        result.analyzed_data=s.real('all');result.frequency_mhz=s.frequency();result.nucleus=s.nucleus();
        result.axis_endpoints=[s.unitsToUnits('pt','ppm',0,1),s.unitsToUnits('pt','ppm',r.x.length-1,1)];
        var peaks=s.peaks();result.peaks=[];
        for(var i=0;i<peaks.count;i++){var peak=peaks.at(i);result.peaks.push({id:peak.id,ppm:peak.delta(1),intensity:peak.intensity});}
        var mults=s.multiplets();result.multiplets=[];
        for(var m=0;m<mults.count;m++){
            var mult=mults.at(m),js=mult.jList(false),values=[];
            for(var k=0;k<js.count;k++)values.push(js.at(k));
            result.multiplets.push({id:mult.uuid,ppm:mult.delta,range_ppm:[mult.rangeMin,mult.rangeMax],
                category:mult.category,couplings_hz:values,peak_ids:mult.peaks,
                native_integral:mult.integralValue(1)});
        }
        result.completed=true;
    }catch(e){result.error=String(e);}
    if(doc!==null){doc.destroy();Application.unlockDocument();}
    write(result);Application.exit(result.error?2:0);
}
