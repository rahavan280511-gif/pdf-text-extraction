import os
import PyPDF2


class PDFExtractor:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
        self.metadata = {}
        self.extracted_text = ""

    def validate_file(self):
        """Check if file exists"""
        if not os.path.exists(self.pdf_path):
            raise FileNotFoundError(f"File not found: {self.pdf_path}")

    def extract_metadata(self, reader):
        """Extract PDF metadata"""
        raw_metadata = reader.metadata

        if raw_metadata:
            for key, value in raw_metadata.items():
                clean_key = key.replace("/", "")
                self.metadata[clean_key] = value
        else:
            self.metadata["Info"] = "No metadata available"

    def extract_text(self, reader):
        """Extract text page by page"""
        total_pages = len(reader.pages)
        print(f"\nPDF Loaded Successfully")
        print(f"Total Pages: {total_pages}\n")

        for i, page in enumerate(reader.pages):
            text = page.extract_text()

            print(f"----- Page {i+1} -----")

            if text and text.strip():
                cleaned_text = self.clean_text(text)
                print(cleaned_text)
                self.extracted_text += f"\n----- Page {i+1} -----\n"
                self.extracted_text += cleaned_text + "\n"
            else:
                print("No extractable text found.")
                self.extracted_text += f"\n----- Page {i+1} -----\n"
                self.extracted_text += "[No extractable text]\n"

    @staticmethod
    def clean_text(text):
        """Basic text normalization"""
        text = text.replace("\n", " ")
        text = " ".join(text.split())
        return text.strip()

    def save_output(self, output_path):
        """Save metadata + extracted text to file"""
        with open(output_path, "w", encoding="utf-8") as file:

            file.write("========== PDF METADATA ==========\n")
            for key, value in self.metadata.items():
                file.write(f"{key}: {value}\n")

            file.write("\n========== EXTRACTED TEXT ==========\n")
            file.write(self.extracted_text)

        print(f"\nExtracted data saved to: {output_path}")

    def process(self, output_path=None):
        """Main processing pipeline"""
        self.validate_file()

        try:
            with open(self.pdf_path, "rb") as file:
                reader = PyPDF2.PdfReader(file)

                # Extract metadata
                self.extract_metadata(reader)

                # Print metadata
                print("\n========== PDF METADATA ==========")
                for key, value in self.metadata.items():
                    print(f"{key}: {value}")

                # Extract text
                self.extract_text(reader)

                # Save output if required
                if output_path:
                    self.save_output(output_path)

        except Exception as e:
            print(f"Error while processing PDF: {e}")


# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":

    pdf_path = "data/sample.pdf"       # Change if needed
    output_path = "data/output.txt"    # Output file

    extractor = PDFExtractor(pdf_path)
    extractor.process(output_path)

    print("\nPDF processing completed successfully.")