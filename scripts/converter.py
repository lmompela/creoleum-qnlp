import csv

def convert_txt_to_csv(txt_path, csv_path):
    with open(txt_path, 'r', encoding='utf-8') as infile, open(csv_path, 'w', newline='', encoding='utf-8') as outfile:
        writer = csv.writer(outfile)
        writer.writerow(['token', 'label'])  # header

        for line in infile:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('Column'):  # skip comments/headers
                continue
            parts = line.split('\t')
            if len(parts) >= 3:
                token = parts[1]
                label = parts[2]
                if label == 'French':  # normalize to Not_Creole
                    label = 'Not_Creole'
                writer.writerow([token, label])

# Example usage
convert_txt_to_csv('test.txt', 'test_qnlp.csv')
