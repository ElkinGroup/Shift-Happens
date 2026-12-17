/* Licensed local Modgraph prediction in a fresh, owned Mnova process.
 * Mnova 17: NMRPredictor.predictMolecule(File,nucleus,predictors,solvent).
 * Uses the explicitly requested solvent, never predict()'s global defaults.
 * No preference changes, external prediction server, or source document saves.
 */
function shiftHappensCouplings(root) {
    function read(name) {
        var f = new File(root + '/' + name);
        if (!f.open(File.ReadOnly)) throw new Error('Cannot read request');
        var t = new TextStream(f); t.codec='UTF-8';
        var value=JSON.parse(t.readAll()); f.close(); return value;
    }
    function write(value) {
        var f = new File(root + '/result.json');
        if (!f.open(File.WriteOnly)) throw new Error('Cannot write coupling result');
        var t = new TextStream(f); t.codec='UTF-8';
        t.writeln(JSON.stringify(value)); f.close();
    }
    var result={schema_version:1, started:true, mnova_version:Application.version.full};
    var docs=Application.mainWindow.documents(), doc=null, clean=true;
    for(var i=0;i<docs.length;i++) if(docs[i].pageItems.length) clean=false;
    if(!clean) {result.error='Fresh Mnova process required; existing documents left untouched';write(result);return;}
    result.fresh_session=true;
    try {
        var request=read('request.json');
        result.request_id=request.request_id;
        result.mol_sha256=request.mol_sha256;
        result.solvent=request.solvent;
        result.engine='Modgraph NMRPredict Desktop';
        if(request.schema_version!==1 || request.engine!==result.engine) throw new Error('Unsupported coupling request');
        var plugin=Application.NMRPredictor;
        if(plugin===undefined) throw new Error('Mnova NMRPredict is unavailable; check the installed license');
        var engines=plugin.availablePredictors();
        if(engines.indexOf(result.engine)<0) throw new Error('Local Modgraph NMRPredict Desktop is unavailable');
        write(result);
        doc=new Document(); Application.lockDocument(doc);
        if(!serialization.open(root+'/structure.mol')) throw new Error('Cannot open staged structure');
        var items=doc.itemsByName('Molecule');
        if(items.length!==1) throw new Error('Expected exactly one staged molecule');
        result.native_molblock=new Molecule(items[0]).getMolfile();
        plugin.silentMode=true;
        result.results=plugin.predictMolecule(new File(root+'/structure.mol'),'1H',[result.engine],request.solvent);
        result.completed=true;
    } catch(e) {result.error=String(e);}
    if(doc!==null) {doc.destroy();Application.unlockDocument();}
    write(result);
    Application.exit(result.error ? 2 : 0);
}
