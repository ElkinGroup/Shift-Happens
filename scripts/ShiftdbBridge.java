/* Local API bridge for the unmodified nmrshiftdb2 standalone predictor.
 * Data lookup is performed by upstream PredictionTool.predict(). The public
 * HOSE tables are consulted only to attach provenance of the selected entry.
 * Reference ranges are observed minima/maxima, never confidence intervals.
 */
import java.io.BufferedReader;
import java.io.FileReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.Map;
import java.util.StringTokenizer;
import org.openscience.cdk.DefaultChemObjectBuilder;
import org.openscience.cdk.aromaticity.CDKHueckelAromaticityDetector;
import org.openscience.cdk.interfaces.IAtom;
import org.openscience.cdk.interfaces.IAtomContainer;
import org.openscience.cdk.interfaces.IBond;
import org.openscience.cdk.io.MDLV2000Reader;
import org.openscience.cdk.tools.HOSECodeGenerator;
import org.openscience.cdk.tools.manipulator.AtomContainerManipulator;
import org.openscience.nmrshiftdb.PredictionTool;
import org.openscience.nmrshiftdb.util.ExtendedHOSECodeGenerator;

public final class ShiftdbBridge {
    private static String quote(String text) {
        return "\"" + text.replace("\\", "\\\\").replace("\"", "\\\"")
            .replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t") + "\"";
    }

    // Same public HOSE convention used by the standalone predictor: a code
    // containing N spheres ends with the delimiter for its final sphere.
    private static String prefix(String hose, int spheres) {
        StringTokenizer parts = new StringTokenizer(hose, "()/");
        StringBuilder result = new StringBuilder();
        for (int i = 0; i < spheres; i++) {
            if (parts.hasMoreTokens()) result.append(parts.nextToken());
            result.append(i == 0 ? "(" : i == 3 ? ")" : "/");
        }
        return result.toString();
    }

    private static final class Match {
        final PredictionTool.ValueBean value;
        final String hose, solvent;
        final int spheres;
        final boolean stereo;
        Match(PredictionTool.ValueBean value, String hose, String solvent,
              int spheres, boolean stereo) {
            this.value = value; this.hose = hose; this.solvent = solvent;
            this.spheres = spheres; this.stereo = stereo;
        }
    }

    private static Match findMatch(PredictionTool tool, String normal, String stereo,
                                   String solvent, boolean useStereo) {
        // Upstream first tries solvent-specific entries through sphere 4,
        // then restarts at six spheres using the all-solvent table.
        String[] choices = {solvent, "Unreported"};
        for (int pass = 0; pass < choices.length; pass++) {
            String selected = choices[pass];
            Map<String, PredictionTool.ValueBean> values = tool.mapsmap.get(selected);
            if (values == null) continue;
            int minimum = pass == 0 ? 4 : 1;
            for (int spheres = 6; spheres >= minimum; spheres--) {
                if (useStereo) {
                    String code = prefix(stereo, spheres);
                    PredictionTool.ValueBean value = values.get(code);
                    if (value != null) return new Match(value, code, selected, spheres, !code.equals(prefix(normal, spheres)));
                }
                String code = prefix(normal, spheres);
                PredictionTool.ValueBean value = values.get(code);
                if (value != null) return new Match(value, code, selected, spheres, false);
            }
        }
        return null;
    }

    /* Stay alive and answer one lookup per input line, because starting Java and loading the
     * reference tables takes seconds while a lookup takes milliseconds. A line holds, separated by
     * tabs: MOL file, atomic number, solvent, stereo flag, output file. The answer is written beside
     * the output name and moved into place, so a reader never sees a partial file; a failure leaves
     * its message in "<output>.failed". The process ends when its input closes.
     */
    public static void main(String[] args) throws Exception {
        PredictionTool tool = new PredictionTool();
        BufferedReader requests = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        for (String line = requests.readLine(); line != null; line = requests.readLine()) {
            String[] fields = line.split("\t");
            if (fields.length != 5) continue;
            Path output = Paths.get(fields[4]);
            try {
                String answer = lookup(tool, fields[0], Integer.parseInt(fields[1]), fields[2], Boolean.parseBoolean(fields[3]));
                Path partial = Paths.get(fields[4] + ".new");
                Files.write(partial, answer.getBytes(StandardCharsets.UTF_8));
                Files.move(partial, output, StandardCopyOption.ATOMIC_MOVE);
            } catch (Exception | LinkageError error) {
                Files.write(Paths.get(fields[4] + ".failed"), String.valueOf(error).getBytes(StandardCharsets.UTF_8));
            }
        }
    }

    private static String lookup(PredictionTool tool, String molPath, int nucleus, String solvent,
                                 boolean useStereo) throws Exception {
        IAtomContainer mol;
        try (MDLV2000Reader reader = new MDLV2000Reader(new FileReader(molPath))) {
            mol = reader.read(DefaultChemObjectBuilder.getInstance().newInstance(IAtomContainer.class));
        }
        // The Python worker supplies all explicit hydrogens in verified source
        // order, including stereochemical 2D coordinates and wedge bonds.
        AtomContainerManipulator.percieveAtomTypesAndConfigureAtoms(mol);
        for (IAtom atom : mol.atoms()) atom.setImplicitHydrogenCount(0);
        CDKHueckelAromaticityDetector.detectAromaticity(mol);
        HOSECodeGenerator normalGenerator = new HOSECodeGenerator();
        ExtendedHOSECodeGenerator stereoGenerator = new ExtendedHOSECodeGenerator();
        StringBuilder out = new StringBuilder("{\"atomic_numbers\":[");
        for (int i = 0; i < mol.getAtomCount(); i++) {
            if (i != 0) out.append(',');
            out.append(mol.getAtom(i).getAtomicNumber());
        }
        out.append("],\"bonds\":[");
        boolean first = true;
        for (IBond bond : mol.bonds()) {
            if (!first) out.append(','); first = false;
            out.append('[').append(mol.indexOf(bond.getAtom(0))).append(',')
                .append(mol.indexOf(bond.getAtom(1))).append(']');
        }
        out.append("],\"references\":[");
        first = true;
        for (int i = 0; i < mol.getAtomCount(); i++) {
            IAtom atom = mol.getAtom(i);
            if (atom.getAtomicNumber() != nucleus) continue;
            if (!first) out.append(','); first = false;
            // Clear the upstream HOSE cache to ensure the solvent lookup and
            // entry provenance are independently verified for every atom.
            tool.usedHoseCodes.clear();
            String normal = normalGenerator.getHOSECode(mol, atom, 6, false);
            String stereo = useStereo ? stereoGenerator.getHOSECode(mol, atom, 6, true) : normal;
            boolean atomStereo = useStereo;
            // Some upstream stereo codes have fewer nonempty spheres than
            // their 2D equivalent. The standalone predictor indexes those
            // token streams in parallel and throws if their lengths differ.
            // Fall back explicitly to its 2D path for that atom, retaining
            // the original molecular stereochemistry in the saved input.
            if (new StringTokenizer(stereo, "()/").countTokens()
                < new StringTokenizer(normal, "()/").countTokens()) atomStereo = false;
            float[] shifts = tool.predict(mol, atom, atomStereo, solvent);
            Match match = findMatch(tool, normal, stereo, solvent, atomStereo);
            out.append("{\"provider_index\":").append(i)
                .append(",\"stereo_requested\":").append(useStereo)
                .append(",\"stereo_lookup_available\":").append(atomStereo);
            if (shifts[4] == -1) {
                if (match != null) throw new IllegalStateException("Reference metadata differs from upstream prediction");
                out.append(",\"matched\":false}");
                continue;
            }
            if (match == null || shifts[0] != match.value.min || shifts[1] != match.value.average
                || shifts[2] != match.value.max || shifts[4] != match.spheres) {
                throw new IllegalStateException("Reference metadata differs from upstream prediction");
            }
            out.append(",\"matched\":true,\"min_ppm\":").append(shifts[0])
                .append(",\"mean_ppm\":").append(shifts[1])
                .append(",\"max_ppm\":").append(shifts[2])
                .append(",\"sphere_depth\":").append(match.spheres)
                .append(",\"sample_count\":").append(match.value.numValues)
                .append(",\"stereo_used\":").append(match.stereo)
                .append(",\"hose_code\":").append(quote(match.hose))
                .append(",\"reference_solvent\":").append(quote(match.solvent)).append('}');
        }
        out.append("]}");
        return out.toString();
    }
}
