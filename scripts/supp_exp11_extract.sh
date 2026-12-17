#!/usr/bin/env bash
# Stage only unparsed CSV records in a new private scratch directory.
set -eu
export LC_ALL=C
umask 077
cd "$(dirname "$0")/.."
target=${1:?provide a new private output directory}
mkdir -m 700 "$target"
src=data/raw/realworld/ugr16
extract() {
    local name=$1 begin=$2 end=$3
    local codes
    tar -I pigz -xOf "$src/${name}_csv.tar.gz" | awk -F, -v start="$begin" -v stop="$end" -v out="$target" -v name="$name" '
        substr($0,1,19)<start {next}
        NF>=13 {
            ts=$1
            if (ts>=stop) {
                if (name=="august_week1") {print "cutoff",ts; exit}
                next
            }
            if (ts>=start && (substr(ts,15,2)+0)%15==0 && (substr(ts,18,2)+0)<30) {
                dst=out "/" substr(ts,1,10) "_" substr(ts,12,2) substr(ts,15,2) ".csv"
                print $0 >> dst
                n++
            }
        }
        END {print name,n+0,"raw rows"}'
    codes=("${PIPESTATUS[@]}")
    [[ ${codes[1]} == 0 ]] || return 1
    [[ ${codes[0]} == 0 || ( $name == august_week1 && ${codes[0]} == 141 ) ]]
}
extract july_week5 "2016-07-31 00:00:00" "2016-08-01 00:00:00" &
july=$!
extract august_week1 "2016-08-01 00:00:00" "2016-08-02 12:00:00" &
aug=$!
wait "$july"
wait "$aug"
echo 'Raw extraction finished. Verify every window against Exp 8 before measurement.'
